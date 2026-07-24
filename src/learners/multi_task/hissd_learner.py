import copy
import random
from sre_compile import dis

from numpy import log
from components.episode_buffer import EpisodeBatch
from modules.mixers.multi_task.vdn import VDNMixer
from modules.mixers.qmix import QMixer
from modules.mixers.multi_task.qattn import QMixer as MTAttnQMixer
import torch as th
from torch.optim import RMSprop, Adam, AdamW
import torch.nn.functional as F
import math

import os


class HISSDLearner:
    def __init__(self, mac, logger, main_args):
        self.main_args = main_args
        self.mac = mac
        self.logger = logger

        # get some attributes from mac
        self.task2args = mac.task2args
        self.task2n_agents = mac.task2n_agents
        self.surrogate_decomposer = mac.surrogate_decomposer
        self.task2decomposer = mac.task2decomposer

        self.params = list(mac.parameters())

        self.last_target_update_episode = 0

        self.mixer = None
        if main_args.mixer is not None:
            if main_args.mixer == "vdn":
                self.mixer = VDNMixer()
            elif main_args.mixer == "mt_qattn":
                self.mixer = MTAttnQMixer(self.surrogate_decomposer, main_args)
            else:
                raise ValueError(f"Mixer {main_args.mixer} not recognised.")
            self.params += list(self.mixer.parameters())
            self.target_mixer = copy.deepcopy(self.mixer)

        self._reset_optimizer()

        # a little wasteful to deepcopy (e.g. duplicates action selector), but should work for any MAC
        self.target_mac = copy.deepcopy(mac)

        # define attributes for each specific task
        self.task2train_info, self.task2encoder_params, self.task2encoder_optimiser = (
            {},
            {},
            {},
        )
        for task in self.task2args:
            task_args = self.task2args[task]
            self.task2train_info[task] = {}
            self.task2train_info[task]["log_stats_t"] = (
                -task_args.learner_log_interval - 1
            )

        self.c = main_args.c_step
        self.skill_dim = main_args.skill_dim
        self.beta = main_args.beta
        self.alpha = main_args.coef_conservative
        self.phi = main_args.coef_dist
        self.kl_weight = main_args.coef_kl
        self.entity_embed_dim = main_args.entity_embed_dim
        self.device = None
        self.ssl_type = main_args.ssl_type
        self.ssl_tw = main_args.ssl_time_window
        self.double_neg = main_args.double_neg
        self.td_weight = main_args.td_weight
        self.adaptation = main_args.adaptation
        self.epsilon = main_args.epsilon
        self.value_loss_enabled = getattr(main_args, "value_loss_enabled", True)
        self.value_loss_type = getattr(main_args, "value_loss_type", "smdp")
        self.smdp_value_max_duration = int(
            getattr(main_args, "smdp_value_max_duration", 20)
        )
        self.semantic_skill_supervision = getattr(
            main_args, "semantic_skill_supervision", True
        )
        self.semantic_boundary_coef = getattr(main_args, "semantic_boundary_coef", 1.0)
        self.semantic_skill_coef = getattr(main_args, "semantic_skill_coef", 1.0)
        self.semantic_align_coef = getattr(main_args, "semantic_align_coef", 0.1)
        self.semantic_boundary_skill_weight = getattr(
            main_args, "semantic_boundary_skill_weight", 1.0
        )
        self.semantic_ignore_skill_ids = self._parse_ignore_skill_ids(
            getattr(main_args, "semantic_ignore_skill_ids", [])
        )

        self.pretrain_steps = 0
        self.training_steps = 0
        self.reset_last_batch()

    @staticmethod
    def _parse_ignore_skill_ids(value):
        if value is None or value == "":
            return []
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return []
            value = value.strip("[]")
            return [int(item.strip()) for item in value.split(",") if item.strip()]
        if isinstance(value, (list, tuple, set)):
            return [int(item) for item in value]
        return [int(value)]

    def _semantic_valid_skill_mask(self, batch, skill_target, base_mask):
        valid = base_mask.clone()
        keys = batch.keys()
        if "skill_valid" in keys:
            valid = valid & (batch["skill_valid"][:, : skill_target.shape[1]].float().squeeze(-1).to(skill_target.device) > 0.5)
        else:
            for ignore_id in self.semantic_ignore_skill_ids:
                valid = valid & (skill_target != ignore_id)
        return valid

    def _reset_optimizer(self):
        if self.main_args.optim_type.lower() == "rmsprop":
            self.pre_optimiser = RMSprop(
                params=self.params,
                lr=self.main_args.lr,
                alpha=self.main_args.optim_alpha,
                eps=self.main_args.optim_eps,
                weight_decay=self.main_args.weight_decay,
            )
            self.optimiser = RMSprop(
                params=self.params,
                lr=self.main_args.lr,
                alpha=self.main_args.optim_alpha,
                eps=self.main_args.optim_eps,
                weight_decay=self.main_args.weight_decay,
            )
        elif self.main_args.optim_type.lower() == "adam":
            self.pre_optimiser = Adam(
                params=self.params,
                lr=self.main_args.lr,
                weight_decay=self.main_args.weight_decay,
            )
            self.optimiser = Adam(
                params=self.params,
                lr=self.main_args.critic_lr,
                weight_decay=self.main_args.weight_decay,
            )
        elif self.main_args.optim_type.lower() == "adamw":
            self.pre_optimiser = AdamW(
                params=self.params,
                lr=self.main_args.lr,
                weight_decay=self.main_args.weight_decay,
            )
            self.optimiser = AdamW(
                params=self.params,
                lr=self.main_args.critic_lr,
                weight_decay=self.main_args.weight_decay,
            )
        else:
            raise ValueError("Invalid optimiser type", self.main_args.optim_type)
        self.pre_optimiser.zero_grad()
        self.optimiser.zero_grad()

    def zero_grad(self):
        self.pre_optimiser.zero_grad()
        self.optimiser.zero_grad()

    def update(self, pretrain=True):
        grad_norm = th.nn.utils.clip_grad_norm_(
            self.params, self.main_args.grad_norm_clip
        )
        if pretrain:
            self.pre_optimiser.step()
            self.pre_optimiser.zero_grad()
        else:
            self.optimiser.step()
            self.optimiser.zero_grad()

    def l2_loss(self, x, y):
        x = F.normalize(x, dim=-1, p=2)
        y = F.normalize(y, dim=-1, p=2)
        return 2 - 2 * (x * y).sum(dim=-1)

    def contrastive_loss(self, obs, obs_pos, obs_neg):
        # obs & obs_pos: 1, dim; obs_neg: bs, dim
        obs_ = th.cat([obs, obs_neg.detach()], dim=0)
        obs_pos_ = th.cat([obs_pos, obs_neg], dim=0).detach()
        logits = self.mac.forward_contrastive(obs_, obs_pos_)
        labels = th.zeros(logits.shape[0]).long().to(self.device)
        loss = F.cross_entropy(logits, labels)
        return loss

    def reset_last_batch(self):
        self.last_task = ""
        self.last_batch = {}

    def update_last_batch(self, cur_task, cur_batch):
        if not self.double_neg:
            if cur_task != self.last_task:
                self.reset_last_batch()
                self.last_batch[cur_task] = cur_batch
        else:
            self.last_batch[cur_task] = cur_batch
        self.last_task = cur_task

    def compute_neg_sample(self, batch, task):
        target_outs = []
        agent_random = random.randint(0, self.task2n_agents[task] - 1)
        self.target_mac.init_hidden(batch.batch_size, task)
        for t in range(batch.max_seq_length - self.c):
            with th.no_grad():
                target_mac_out, _ = self.target_mac.forward_discriminator(
                    batch, t=t, task=task
                )
                target_mac_out = target_mac_out[:, agent_random]
            target_outs.append(target_mac_out)
        target_outs = th.cat(target_outs, dim=1).reshape(
            -1, self.main_args.entity_embed_dim
        )

        return target_outs

    def train_vae(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        task: str,
        ssl_loss=None,
    ):
        rewards = batch["reward"][:, :]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :].float()
        mask = batch["filled"][:, :].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        dec_loss = 0.0
        b, t, n = actions.shape[0], actions.shape[1], actions.shape[2]
        self.mac.init_hidden(batch.batch_size, task)
        if getattr(self.main_args, "semantic_persistent_team_skill", False):
            team_skill = None
            for t in range(batch.max_seq_length - 1):
                agent_outs, _ = self.mac.forward_planner(
                    batch, t=t, task=task, actions=actions[:, t], hrl=False
                )
                act_agent_outs = self.mac.forward_planner_feedforward(agent_outs)
                aux_out = self.mac.forward_planner_aux(act_agent_outs, task)
                if (
                    t == 0
                    or team_skill is None
                    or not self._has_semantic_skill_data(batch)
                    or getattr(self.main_args, "semantic_step_level_team_skill", False)
                ):
                    switch = th.ones(batch.batch_size, device=actions.device, dtype=th.bool)
                else:
                    switch = batch["skill_flag"][:, t].float().reshape(-1).to(actions.device) > 0.5
                    skill_target_t = batch["skill_id"][:, t].long().reshape(-1).to(actions.device)
                    valid_skill_t = self._semantic_valid_skill_mask(
                        batch, skill_target_t.reshape(-1, 1), switch.reshape(-1, 1)
                    ).reshape(-1)
                    switch = switch & valid_skill_t
                team_skill = aux_out["team_skill"] if team_skill is None else th.where(
                    switch.reshape(-1, 1), aux_out["team_skill"], team_skill
                )
                _, discr_h = self.mac.forward_discriminator(batch, t=t, task=task)
                act_out, _ = self.mac.forward_global_action(
                    batch, act_agent_outs, discr_h, t, task, team_skill=team_skill
                )
                _, _, n, a = act_out.shape
                step_loss = F.cross_entropy(
                    act_out.reshape(-1, a),
                    actions[:, t].squeeze(-1).reshape(-1),
                    reduction="none",
                ).reshape(b, n)
                step_mask = mask[:, t].reshape(b, 1)
                dec_loss += (step_loss * step_mask).sum() / (step_mask.sum() * n).clamp_min(1.0)
            vae_denominator = max(batch.max_seq_length - 1, 1)
        else:
            t = 0
            while t < batch.max_seq_length - self.c:
                act_outs = []
                agent_outs, _ = self.mac.forward_planner(
                    batch, t=t, task=task, actions=actions[:, t], hrl=True
                )
                act_agent_outs = self.mac.forward_planner_feedforward(agent_outs)
                for i in range(self.c):
                    _, discr_h = self.mac.forward_discriminator(batch, t=t + i, task=task)
                    act_out, _ = self.mac.forward_global_action(
                        batch, act_agent_outs, discr_h, t + i, task
                    )
                    act_outs.append(act_out)
                act_outs = th.stack(act_outs, dim=1)
                _, _, n, a = act_out.shape
                dec_loss += (
                    F.cross_entropy(
                        act_outs.reshape(-1, a),
                        actions[:, t : t + self.c].squeeze(-1).reshape(-1),
                        reduction="sum",
                    )
                    / mask[:, t : t + self.c].sum()
                ) / n
                t += self.c
            vae_denominator = max(batch.max_seq_length - self.c, 1)

        if (
            len(self.last_batch) != 0
            and self.ssl_type == "moco"
            and not self.main_args.adaptation
        ):
            ssl_loss = 0.0
            self.mac.init_hidden(batch.batch_size, task)

            cur_random = random.randint(0, self.task2n_agents[task] - 1)
            pos_random = random.randint(0, self.task2n_agents[task] - 1)
            while pos_random == cur_random:
                pos_random = random.randint(0, self.task2n_agents[task] - 1)
            cur_t = random.randint(0, batch.max_seq_length - self.c - 1)

            mac_out, _ = self.mac.forward_discriminator(batch, t=cur_t, task=task)
            cur_out, pos_out = mac_out[:, cur_random], mac_out[:, pos_random]

            total_target = []
            for i, task_ in enumerate(self.last_batch):
                if task_ == task:
                    continue
                target_outs = self.compute_neg_sample(self.last_batch[task_], task_)
                total_target.append(target_outs)
            total_target = th.cat(total_target, dim=0)

            for _ in range(cur_out.shape[0]):
                ssl_loss += self.contrastive_loss(
                    cur_out, pos_out.detach(), target_outs.detach()
                )
            ssl_loss = ssl_loss / cur_out.shape[0]

        elif (
            len(self.last_batch) != 0
            and self.ssl_type == "byol"
            and not self.main_args.adaptation
        ):
            ssl_loss = 0.0
            cur_outs, pos_outs = [], []
            target_cur_outs, target_pos_outs = [], []
            self.mac.init_hidden(batch.batch_size, task)
            self.target_mac.init_hidden(batch.batch_size, task)

            for t in range(batch.max_seq_length - self.c):
                mac_out, _ = self.mac.forward_discriminator(batch, t=t, task=task)
                cur_random = random.randint(0, self.task2n_agents[task] - 1)
                pos_random = random.randint(0, self.task2n_agents[task] - 1)
                while pos_random == cur_random:
                    pos_random = random.randint(0, self.task2n_agents[task] - 1)
                cur_out, pos_out = mac_out[:, cur_random], mac_out[:, pos_random]
                cur_outs.append(cur_out)
                pos_outs.append(pos_out)

                with th.no_grad():
                    target_mac_out, _ = self.target_mac.forward_discriminator(
                        batch, t=t, task=task
                    )
                    cur_random = random.randint(0, self.task2n_agents[task] - 1)
                    pos_random = random.randint(0, self.task2n_agents[task] - 1)
                    while pos_random == cur_random:
                        pos_random = random.randint(0, self.task2n_agents[task] - 1)
                    target_cur_out, target_pos_out = (
                        target_mac_out[:, cur_random],
                        target_mac_out[:, pos_random],
                    )
                    target_cur_outs.append(target_cur_out)
                    target_pos_outs.append(target_pos_out)

            n_random = random.randint(0, self.ssl_tw - 1)
            cur_outs, pos_outs = th.stack(cur_outs, dim=1), th.stack(pos_outs, dim=1)
            target_cur_outs, target_pos_outs = th.stack(
                target_cur_outs, dim=1
            ), th.stack(target_pos_outs, dim=1)
            if n_random != 0 and n_random < batch.max_seq_length - self.c:
                cur_outs, pos_outs = cur_outs[:, :-n_random].reshape(
                    -1, self.entity_embed_dim
                ), pos_outs[:, n_random:].reshape(-1, self.entity_embed_dim)
                target_cur_outs, target_pos_outs = target_cur_outs[
                    :, :-n_random
                ].reshape(-1, self.entity_embed_dim), target_pos_outs[
                    :, n_random:
                ].reshape(
                    -1, self.entity_embed_dim
                )

            ssl_loss = (
                self.l2_loss(cur_outs, target_pos_outs.detach()).mean()
                + self.l2_loss(target_cur_outs.detach(), pos_outs).mean()
            ) / 2

        else:
            ssl_loss = th.tensor(0.0)
        
        vae_loss = dec_loss / vae_denominator
        loss = vae_loss
        if ssl_loss is not None:
            loss += self.beta * ssl_loss

        loss.backward()

        return vae_loss, ssl_loss

    def test_vae(self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str):
        rewards = batch["reward"][:, :]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :].float()
        mask = batch["filled"][:, :].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        # # Calculate estimated Q-Values
        self.mac.init_hidden(batch.batch_size, task)

        dec_loss = 0.0  ### batch time agent skill
        self.mac.init_hidden(batch.batch_size, task)
        for t in range(batch.max_seq_length - self.c):
            seq_action_output = self.mac.forward_seq_action(batch, t, task=task)
            b, c, n, a = seq_action_output.size()
            dec_loss += (
                F.cross_entropy(
                    seq_action_output.reshape(-1, a),
                    actions[:, t : t + self.c].squeeze(-1).reshape(-1),
                    reduction="sum",
                )
                / mask[:, t : t + self.c].sum()
            ) / n

        vae_loss = dec_loss / (batch.max_seq_length - self.c)
        loss = vae_loss

        self.logger.log_stat(f"train/{task}/test_vae_loss", loss.item(), t_env)

    def _mixed_value_outputs(self, batch, task):
        values = []
        target_values = []
        self.mac.init_hidden(batch.batch_size, task)
        self.target_mac.init_hidden(batch.batch_size, task)
        for t in range(batch.max_seq_length):
            values.append(self.mac.forward_value(batch, t=t, task=task))
            with th.no_grad():
                target_values.append(self.target_mac.forward_value(batch, t=t, task=task))

        values = th.stack(values, dim=1)
        target_values = th.stack(target_values, dim=1)
        if self.mixer is not None:
            mixed_values = self.mixer(
                values, batch["state"][:, :], self.task2decomposer[task]
            )
            with th.no_grad():
                target_mixed_values = self.target_mixer(
                    target_values, batch["state"][:, :], self.task2decomposer[task]
                ).detach()
        else:
            mixed_values = values.sum(dim=2)
            target_mixed_values = target_values.sum(dim=2).detach()
        return mixed_values, target_mixed_values

    def _build_active_team_skill_sequence(self, batch, task, use_target=False):
        mac = self.target_mac if use_target else self.mac
        with th.no_grad():
            mac.init_hidden(batch.batch_size, task)
            active_team_skill = None
            active_team_skills = []
            actions = batch["actions"][:, :]
            for t in range(batch.max_seq_length):
                planner_out, _ = mac.forward_planner(
                    batch, t=t, task=task, actions=actions[:, t], hrl=False
                )
                act_agent_outs = mac.forward_planner_feedforward(planner_out)
                aux_out = mac.forward_planner_aux(act_agent_outs, task)
                candidate_team_skill = aux_out["team_skill"]
                if t == 0 or active_team_skill is None:
                    switch = th.ones(
                        batch.batch_size, device=candidate_team_skill.device, dtype=th.bool
                    )
                else:
                    switch = (
                        batch["skill_flag"][:, t]
                        .float()
                        .reshape(-1)
                        .to(candidate_team_skill.device)
                        > 0.5
                    )
                    skill_target_t = (
                        batch["skill_id"][:, t]
                        .long()
                        .reshape(-1)
                        .to(candidate_team_skill.device)
                    )
                    valid_skill_t = self._semantic_valid_skill_mask(
                        batch, skill_target_t.reshape(-1, 1), switch.reshape(-1, 1)
                    ).reshape(-1)
                    switch = switch & valid_skill_t
                active_team_skill = (
                    candidate_team_skill
                    if active_team_skill is None
                    else th.where(
                        switch.reshape(-1, 1), candidate_team_skill, active_team_skill
                    )
                )
                active_team_skills.append(active_team_skill)
            return th.stack(active_team_skills, dim=1)

    def _mixed_skill_value_outputs(self, batch, task):
        active_team_skills = self._build_active_team_skill_sequence(
            batch, task, use_target=False
        )
        target_active_team_skills = self._build_active_team_skill_sequence(
            batch, task, use_target=True
        )
        values = []
        target_values = []
        self.mac.init_hidden(batch.batch_size, task)
        self.target_mac.init_hidden(batch.batch_size, task)
        for t in range(batch.max_seq_length):
            values.append(
                self.mac.forward_value(
                    batch, t=t, task=task, team_skill=active_team_skills[:, t]
                )
            )
            with th.no_grad():
                target_values.append(
                    self.target_mac.forward_value(
                        batch,
                        t=t,
                        task=task,
                        team_skill=target_active_team_skills[:, t],
                    )
                )

        values = th.stack(values, dim=1)
        target_values = th.stack(target_values, dim=1)
        if self.mixer is not None:
            mixed_values = self.mixer(
                values, batch["state"][:, :], self.task2decomposer[task]
            )
            with th.no_grad():
                target_mixed_values = self.target_mixer(
                    target_values, batch["state"][:, :], self.task2decomposer[task]
                ).detach()
        else:
            mixed_values = values.sum(dim=2)
            target_mixed_values = target_values.sum(dim=2).detach()
        return mixed_values, target_mixed_values

    def _compute_step_td_error(self, batch, mixed_values, target_mixed_values):
        rewards = batch["reward"][:, :].reshape(-1, batch.max_seq_length, 1)
        terminated = batch["terminated"][:, :].float()
        filled = batch["filled"][:, :].float()
        filled[:, 1:] = filled[:, 1:] * (1 - terminated[:, :-1])

        cs_rewards = batch["reward"][:, :].clone()
        discount = self.main_args.gamma
        for i in range(1, self.c):
            cs_rewards[:, : -self.c] += discount * rewards[:, i : -(self.c - i)]
            discount *= self.main_args.gamma

        td_error = (
            mixed_values[:, : -self.c]
            - cs_rewards[:, : -self.c]
            - discount
            * (1 - terminated[:, self.c - 1 : -1])
            * target_mixed_values[:, self.c :].detach()
        )
        mask = filled.expand_as(mixed_values)[:, : -self.c]
        return td_error, mask, None

    @staticmethod
    def _smdp_segment_durations_from_starts(
        valid_start, filled, terminated, max_duration
    ):
        device = filled.device
        bs = filled.shape[0]
        max_start_t = valid_start.shape[1]
        max_duration = max(1, int(max_duration))
        durations = th.ones(bs, max_start_t, device=device, dtype=th.long)

        for t in range(max_start_t):
            remaining = max_start_t - t
            limit = min(max_duration, remaining)
            cur_duration = th.full((bs,), limit, device=device, dtype=th.long)
            for d in range(1, limit + 1):
                end_t = t + d
                boundary = (
                    valid_start[:, end_t]
                    if end_t < max_start_t
                    else th.ones(bs, device=device, dtype=th.bool)
                )
                invalid = (
                    filled[:, end_t] <= 0
                    if end_t < filled.shape[1]
                    else th.ones(bs, device=device, dtype=th.bool)
                )
                terminal = (
                    terminated[:, end_t - 1] > 0.5
                    if end_t - 1 < terminated.shape[1]
                    else th.ones(bs, device=device, dtype=th.bool)
                )
                first_end = (cur_duration == limit) & (boundary | invalid | terminal)
                cur_duration = th.where(
                    first_end,
                    th.full_like(cur_duration, d),
                    cur_duration,
                )
            durations[:, t] = cur_duration.clamp(min=1, max=remaining)
        return durations

    @staticmethod
    def debug_smdp_toy_check():
        skill_flag = th.tensor([[1, 0, 0, 1, 0, 1]], dtype=th.bool)
        max_seq_length = 6
        max_start_t = max_seq_length - 1
        valid_start = skill_flag[:, :max_start_t].clone()
        valid_start[:, 0] = True
        filled = th.ones(1, max_seq_length)
        terminated = th.zeros(1, max_seq_length)
        durations = HISSDLearner._smdp_segment_durations_from_starts(
            valid_start, filled, terminated, max_duration=20
        )
        starts = th.nonzero(valid_start[0], as_tuple=False).reshape(-1).tolist()
        return {
            "starts": starts,
            "durations": {int(t): int(durations[0, t].item()) for t in starts},
            "reward_indices": {
                int(t): list(range(int(t), int(t + durations[0, t].item())))
                for t in starts
            },
            "bootstrap_indices": {
                int(t): int(t + durations[0, t].item()) for t in starts
            },
            "target_bootstrap_q": {
                0: "Q_target(s_3, c_3)",
                3: "Q_target(s_5, c_5)",
            },
        }

    def _semantic_start_mask_and_durations(self, batch, max_start_t):
        device = batch["filled"].device
        terminated = batch["terminated"][:, :].float().squeeze(-1).to(device)
        filled = batch["filled"][:, :].float().squeeze(-1).to(device)
        filled[:, 1:] = filled[:, 1:] * (1 - terminated[:, :-1])
        skill_flag = (
            batch["skill_flag"][:, :max_start_t].float().squeeze(-1).to(device) > 0.5
        )
        start_mask = skill_flag.clone()
        start_mask[:, 0] = True
        valid_time = filled[:, :max_start_t] > 0
        skill_target = batch["skill_id"][:, :max_start_t].long().squeeze(-1).to(device)
        semantic_valid = self._semantic_valid_skill_mask(batch, skill_target, valid_time)
        valid_start = start_mask & semantic_valid
        valid_start[:, 0] = True
        durations = self._smdp_segment_durations_from_starts(
            valid_start,
            filled,
            terminated,
            self.smdp_value_max_duration,
        )
        mask = valid_time & valid_start
        return mask, durations, filled

    def _compute_smdp_td_error(self, batch, mixed_values, target_mixed_values):
        if not self._has_semantic_skill_data(batch):
            return self._compute_step_td_error(batch, mixed_values, target_mixed_values)

        rewards = batch["reward"][:, :].reshape(batch.batch_size, batch.max_seq_length, 1)
        terminated = batch["terminated"][:, :].float()
        max_start_t = batch.max_seq_length - 1
        start_mask, durations, filled = self._semantic_start_mask_and_durations(
            batch, max_start_t
        )
        bs_index = th.arange(batch.batch_size, device=rewards.device).unsqueeze(1)
        start_index = th.arange(max_start_t, device=rewards.device).unsqueeze(0)
        end_index = start_index + durations

        smdp_rewards = th.zeros(batch.batch_size, max_start_t, 1, device=rewards.device)
        discount_powers = th.ones(batch.batch_size, max_start_t, 1, device=rewards.device)
        gamma = self.main_args.gamma
        for d in range(int(self.smdp_value_max_duration)):
            active = durations > d
            reward_t = start_index + d
            valid = active & (reward_t < rewards.shape[1])
            reward_idx = reward_t.clamp(max=rewards.shape[1] - 1)
            step_rewards = rewards[bs_index, reward_idx]
            smdp_rewards += (gamma ** d) * step_rewards * valid.unsqueeze(-1).float()
        discount_powers = (gamma ** durations).unsqueeze(-1).float()

        end_values = target_mixed_values[bs_index, end_index.clamp(max=target_mixed_values.shape[1] - 1)]
        end_terminated = terminated[bs_index, (end_index - 1).clamp(max=terminated.shape[1] - 1)]
        end_filled = filled[bs_index, end_index.clamp(max=filled.shape[1] - 1)].unsqueeze(-1)
        bootstrap_mask = (1 - end_terminated) * end_filled
        td_error = (
            mixed_values[:, :max_start_t]
            - smdp_rewards
            - discount_powers * bootstrap_mask * end_values.detach()
        )
        mask = start_mask.unsqueeze(-1).float().expand_as(td_error)
        return td_error, mask, durations.float()

    def train_value(self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str):
        use_smdp = self.value_loss_type == "smdp"
        if use_smdp and self._has_semantic_skill_data(batch):
            mixed_values, target_mixed_values = self._mixed_skill_value_outputs(batch, task)
        else:
            mixed_values, target_mixed_values = self._mixed_value_outputs(batch, task)
        if use_smdp:
            td_error, mask, durations = self._compute_smdp_td_error(
                batch, mixed_values, target_mixed_values
            )
        else:
            td_error, mask, durations = self._compute_step_td_error(
                batch, mixed_values, target_mixed_values
            )
        masked_td_error = td_error * mask
        mask_count = mask.sum()

        if mask_count.item() <= 0:
            value_loss = masked_td_error.sum() * 0.0
        elif self.adaptation:
            value_loss = th.mean((masked_td_error**2).sum()) / mask_count
        else:
            value_loss = (
                th.mean(
                    th.abs(self.epsilon - (masked_td_error < 0).float()).mean()
                    * (masked_td_error**2).sum()
                )
                / mask_count
            )

        self.mac.agent.value.requires_grad_(True)
        value_loss.backward()

        if (
            t_env - self.task2train_info[task]["log_stats_t"]
            >= self.task2args[task].learner_log_interval
        ):
            self.logger.log_stat(
                f"{task}/value_loss_is_smdp",
                1.0 if use_smdp else 0.0,
                t_env,
            )
            if durations is not None:
                valid_duration_mask = mask.squeeze(-1)
                duration_denominator = valid_duration_mask.sum().item()
                duration_mean = (
                    (durations * valid_duration_mask).sum().item()
                    / duration_denominator
                    if duration_denominator > 0
                    else 0.0
                )
                filled_valid = batch["filled"][:, : durations.shape[1]].float().sum().item()
                self.logger.log_stat(
                    f"{task}/smdp_value_duration_mean",
                    duration_mean,
                    t_env,
                )
                self.logger.log_stat(
                    f"{task}/smdp_segment_start_ratio",
                    duration_denominator / max(filled_valid, 1.0),
                    t_env,
                )
                self.logger.log_stat(
                    f"{task}/smdp_value_mask_count",
                    duration_denominator,
                    t_env,
                )
                self.logger.log_stat(
                    f"{task}/smdp_value_uses_team_skill",
                    1.0 if use_smdp and self._has_semantic_skill_data(batch) else 0.0,
                    t_env,
                )

        return value_loss

    def _zero_value_loss(self, batch):
        device = getattr(batch, "device", None)
        if device is None:
            device = next(self.mac.parameters()).device
        return th.tensor(0.0, device=device)
        ####

    def train_planner(
        self,
        batch: EpisodeBatch,
        t_env: int,
        episode_num: int,
        task: str,
        v_loss=None,
        dec_loss=None,
        cls_loss=None,
        ssl_loss=None,
    ):
        # Get the relevant quantities
        rewards = batch["reward"][:, :]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :].float()
        mask = batch["filled"][:, :].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        mac_value = []
        planner_loss = 0.0
        planner_aux_outs = []
        b, t, n = actions.shape[0], actions.shape[1], actions.shape[2]

        self.mac.init_hidden(batch.batch_size, task)
        self.target_mac.init_hidden(batch.batch_size, task)
        for t in range(batch.max_seq_length - self.c):
            out_h, obs_loss = self.mac.forward_planner(
                batch,
                t=t,
                task=task,
                actions=actions[:, t],
                training=True,
                loss_out=True,
            )
            value_out_h = self.mac.forward_planner_feedforward(
                out_h, forward_type="value"
            )
            mac_value.append(value_out_h)
            if self._has_semantic_skill_data(batch):
                semantic_out_h = self.mac.forward_planner_feedforward(
                    out_h, forward_type="action"
                )
                planner_aux_outs.append(self.mac.forward_planner_aux(semantic_out_h, task))
            planner_loss += obs_loss

        t = batch.max_seq_length - self.c
        for i in range(self.c):
            out_h, _ = self.mac.forward_planner(
                batch, t=t + i, task=task, actions=actions[:, t + i]
            )
            value_out_h = self.mac.forward_planner_feedforward(
                out_h, forward_type="value"
            )
            mac_value.append(value_out_h)

        #### value net inference
        value_pre = []
        target_value_pre = []
        for t in range(batch.max_seq_length):
            value = self.mac.forward_value(batch, t=t, task=task)
            with th.no_grad():
                target_value = self.target_mac.forward_value_skill(
                    batch, mac_value[t], task=task
                )
            value_pre.append(value)
            target_value_pre.append(target_value)

        value_pre = th.stack(value_pre, dim=1)
        target_value_pre = th.stack(target_value_pre, dim=1)

        if self.mixer is not None:
            mixed_values = self.mixer(
                value_pre, batch["state"][:, :], self.task2decomposer[task]
            )
            target_mixed_values = self.target_mixer(
                target_value_pre, batch["state"][:, :], self.task2decomposer[task]
            ).detach()
        else:
            mixed_values = value_pre.sum(dim=2)
            target_mixed_values = target_value_pre.sum().detach()

        cs_rewards = batch["reward"]
        discount = self.main_args.gamma
        for i in range(1, self.c):
            cs_rewards[:, : -self.c] += discount * rewards[:, i : -(self.c - i)]
            discount *= self.main_args.gamma

        if self.adaptation:
            loss = -mixed_values.sum() / mask.sum()
        else:
            td_error = (
                discount * target_mixed_values[:, self.c :].detach()
                + cs_rewards[:, : -self.c]
                - mixed_values[:, : -self.c]
            )
            planner_loss = planner_loss / (batch.max_seq_length - self.c)
            mask = mask.expand_as(mixed_values)
            td_error = (td_error * mask[:, : -self.c]).sum() / mask[:, : -self.c].sum()
            weight = th.exp(td_error * self.td_weight)
            weight = th.clamp_max(weight, 100.0).detach()
            loss = weight * planner_loss

        semantic_planner_loss, semantic_stats = self._compute_semantic_planner_loss(
            batch, planner_aux_outs, batch["filled"][:, :].float(), t_env, task
        )
        loss = loss + semantic_planner_loss
        total_loss_for_log = loss.detach()

        self.mac.agent.value.requires_grad_(False)
        loss.backward()

        # episode_num should be pulic
        if (
            t_env - self.last_target_update_episode
        ) / self.main_args.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_episode = t_env

        if (
            t_env - self.task2train_info[task]["log_stats_t"]
            >= self.task2args[task].learner_log_interval
        ):
            self.logger.log_stat(f"{task}/total_loss", total_loss_for_log.item(), t_env)
            self.logger.log_stat(f"{task}/dec_loss", dec_loss.item(), t_env)
            self.logger.log_stat(f"{task}/value_loss", v_loss.item(), t_env)
            self.logger.log_stat(f"{task}/plan_loss", planner_loss.item(), t_env)
            self.logger.log_stat(f"{task}/ssl_loss", ssl_loss.item(), t_env)
            self.logger.log_stat(
                f"{task}/semantic_total_loss",
                semantic_stats["total"].item(),
                t_env,
            )
            self.logger.log_stat(
                f"{task}/semantic_boundary_loss",
                semantic_stats["boundary"].item(),
                t_env,
            )
            self.logger.log_stat(
                f"{task}/semantic_skill_loss",
                semantic_stats["skill"].item(),
                t_env,
            )
            self.logger.log_stat(
                f"{task}/semantic_align_loss",
                semantic_stats["align"].item(),
                t_env,
            )

    def train_ssl(self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str):
        # Get the relevant quantities
        rewards = batch["reward"][:, :]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :].float()
        mask = batch["filled"][:, :].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        ssl_loss = 0.0
        target_outs, target_outs_h = [], []
        self.mac.init_hidden(batch.batch_size, task)
        self.target_mac.init_hidden(batch.batch_size, task)

        cur_random, last_random = random.randint(
            0, self.task2n_agents[task] - 1
        ), random.randint(0, self.task2n_agents[self.last_task] - 1)
        pos_random = random.randint(0, self.task2n_agents[task] - 1)
        while pos_random == cur_random:
            pos_random = random.randint(0, self.task2n_agents[task] - 1)
        cur_t = random.randint(0, batch.max_seq_length - self.c - 1)

        mac_out, _ = self.mac.forward_discriminator(batch, t=cur_t, task=task)
        cur_out, pos_out = mac_out[:, cur_random], mac_out[:, pos_random]
        for t in range(self.last_batch.max_seq_length - self.c):
            with th.no_grad():
                target_mac_out, _ = self.target_mac.forward_discriminator(
                    self.last_batch, t=t, task=self.last_task
                )
                target_mac_out = target_mac_out[:, last_random]
            target_outs.append(target_mac_out)

        target_outs = th.cat(target_outs, dim=1).reshape(
            -1, self.main_args.entity_embed_dim
        )

        for _ in range(cur_out.shape[0]):
            ssl_loss += self.contrastive_loss(
                cur_out, pos_out.detach(), target_outs.detach()
            )
        ssl_loss = ssl_loss / cur_out.shape[0]

        ssl_loss.backward()

        return ssl_loss

    def _has_semantic_skill_data(self, batch):
        if not self.semantic_skill_supervision:
            return False
        keys = batch.keys()
        return (
            "skill_flag" in keys
            and "skill_id" in keys
            and "skill_embedding" in keys
        )

    def _compute_semantic_planner_loss(
        self, batch, aux_outs, mask, t_env, task
    ):
        device = mask.device
        zero = th.tensor(0.0, device=device)
        if not self._has_semantic_skill_data(batch) or len(aux_outs) == 0:
            return zero, {
                "boundary": zero,
                "skill": zero,
                "align": zero,
            }

        boundary_logits = th.stack(
            [x["boundary_logits"] for x in aux_outs], dim=1
        ).squeeze(-1)
        skill_logits = th.stack(
            [x["skill_logits"] for x in aux_outs], dim=1
        )
        semantic_pred = th.stack(
            [x["semantic_embedding"] for x in aux_outs], dim=1
        )

        pred_len = boundary_logits.shape[1]
        valid_mask = mask[:, :pred_len].squeeze(-1) > 0

        boundary_target = (
            batch["skill_flag"][:, :pred_len].float().squeeze(-1).to(device)
        )
        skill_target = batch["skill_id"][:, :pred_len].long().squeeze(-1).to(device)
        semantic_valid_mask = self._semantic_valid_skill_mask(
            batch, skill_target, valid_mask
        )
        boundary_loss = F.binary_cross_entropy_with_logits(
            boundary_logits[semantic_valid_mask],
            boundary_target[semantic_valid_mask],
        ) if semantic_valid_mask.any() else zero

        skill_valid_mask = semantic_valid_mask & (skill_target >= 0) & (
            skill_target < skill_logits.shape[-1]
        )
        if skill_valid_mask.any():
            skill_ce = F.cross_entropy(
                skill_logits[skill_valid_mask],
                skill_target[skill_valid_mask],
                reduction="none",
            )
            skill_weights = 1.0 + (
                self.semantic_boundary_skill_weight
                * boundary_target[skill_valid_mask]
            )
            skill_loss = (skill_ce * skill_weights).sum() / skill_weights.sum()
        else:
            skill_loss = zero

        semantic_target = batch["skill_embedding"][:, :pred_len].float().to(device)
        if semantic_pred.shape[-1] == semantic_target.shape[-1] and semantic_valid_mask.any():
            align_loss = (
                1
                - F.cosine_similarity(
                    semantic_pred[semantic_valid_mask], semantic_target[semantic_valid_mask], dim=-1
                )
            ).mean()
        else:
            align_loss = zero

        loss = (
            self.semantic_boundary_coef * boundary_loss
            + self.semantic_skill_coef * skill_loss
            + self.semantic_align_coef * align_loss
        )
        return loss, {
            "total": loss.detach(),
            "boundary": boundary_loss.detach(),
            "skill": skill_loss.detach(),
            "align": align_loss.detach(),
        }

    def pretrain(self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str):
        if self.pretrain_steps == 0:
            self._reset_optimizer()
            for t in self.task2args:
                task_args = self.task2args[t]
                self.task2train_info[t]["log_stats_t"] = (
                    -task_args.learner_log_interval - 1
                )

        self.train_vae(batch, t_env, episode_num, task)
        self.pretrain_steps += 1

    def test_pretrain(
        self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str
    ):
        self.test_vae(batch, t_env, episode_num, task)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int, task: str):
        if self.training_steps == 0:
            self._reset_optimizer()
            self.device = batch.device
            for t in self.task2args:
                task_args = self.task2args[t]
                self.task2train_info[t]["log_stats_t"] = (
                    -task_args.learner_log_interval - 1
        )

        if self.adaptation:
            if self.value_loss_enabled:
                v_loss = self.train_value(batch, t_env, episode_num, task)
            else:
                v_loss = self._zero_value_loss(batch)
            self.train_planner(
                batch,
                t_env,
                episode_num,
                task,
                v_loss=th.tensor(0.0),
                dec_loss=th.tensor(0.0),
                ssl_loss=th.tensor(0.0),
            )
        else:
            dec_loss, ssl_loss = self.train_vae(batch, t_env, episode_num, task)
            self.update_last_batch(task, batch)
            self.update(pretrain=False)
            if self.value_loss_enabled:
                v_loss = self.train_value(batch, t_env, episode_num, task)
                self.update(pretrain=False)
            else:
                v_loss = self._zero_value_loss(batch)
            self.train_planner(
                batch,
                t_env,
                episode_num,
                task,
                v_loss=v_loss,
                dec_loss=dec_loss,
                ssl_loss=ssl_loss,
            )
        self.training_steps += 1

    def _update_targets(self):
        self.target_mac.load_state(self.mac)
        if self.mixer is not None:
            self.target_mixer.load_state_dict(self.mixer.state_dict())
        self.logger.console_logger.info("Updated target network")

    def cuda(self):
        self.mac.cuda()
        self.target_mac.cuda()
        if self.mixer is not None:
            self.mixer.cuda()
            self.target_mixer.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        if self.mixer is not None:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        # Not quite right but I don't want to save target networks
        self.target_mac.load_models(path)
        if self.mixer is not None:
            self.mixer.load_state_dict(
                th.load(
                    "{}/mixer.th".format(path),
                    map_location=lambda storage, loc: storage,
                )
            )
        self.optimiser.load_state_dict(
            th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage)
        )
