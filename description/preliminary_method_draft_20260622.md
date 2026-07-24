# Preliminary and Method Draft

```latex
\section{Preliminaries}

\subsection{Offline Multi-task Cooperative MARL}

We consider a set of cooperative multi-agent tasks
$\mathcal{M}=\{\mathcal{M}_k\}_{k=1}^{K}$, where each task is modeled as a
decentralized partially observable Markov decision process. A task
$\mathcal{M}_k$ is defined by
$\langle \mathcal{S}_k, \{\mathcal{O}_{k}^{i}\}_{i=1}^{n_k},
\{\mathcal{A}_{k}^{i}\}_{i=1}^{n_k}, P_k, r_k, \gamma \rangle$.
At timestep $t$, the environment has a global state $s_t \in \mathcal{S}_k$,
and each agent $i$ receives a local observation
$o_t^i \in \mathcal{O}_{k}^{i}$ and selects an action
$a_t^i \in \mathcal{A}_{k}^{i}$. The joint action
$\mathbf{a}_t=(a_t^1,\ldots,a_t^{n_k})$ induces the transition
$P_k(s_{t+1}\mid s_t,\mathbf{a}_t)$ and a shared team reward
$r_k(s_t,\mathbf{a}_t)$. Following the centralized training with decentralized
execution (CTDE) paradigm, global information can be used during training,
while each agent executes its policy based on its local history
$\tau_t^i=(o_{1:t}^i,a_{1:t-1}^i)$.

In the offline multi-task setting, the learner is given static datasets from
source tasks, denoted by $\mathcal{D}=\{\mathcal{D}_k\}_{k=1}^{K}$. Each
$\mathcal{D}_k$ consists of trajectories collected by unknown behavior
policies, and no additional environment interaction is available during
training. The objective is to learn a policy from $\mathcal{D}$ that can be
deployed zero-shot to unseen target tasks $\mathcal{M}_{\mathrm{tar}}$, whose
numbers of agents, enemies, or environment configurations may differ from
those of the source tasks.

\subsection{Skill-based Offline Multi-task MARL}

Skill-based offline multi-task MARL introduces temporal abstractions to capture
reusable cooperative behaviors from offline trajectories. A common formulation
factorizes control into a high-level policy and a low-level policy. The
high-level policy infers a skill variable from agent histories, and the
low-level policy generates primitive actions conditioned on the inferred skill:
\begin{equation}
    c_t^{1:n_k} \sim \pi_{\theta}^{h}(\cdot \mid \tau_t^{1:n_k}), \qquad
    a_t^i \sim \pi_{\theta}^{l}(\cdot \mid \tau_t^i, c_t^i, z_t^i).
\end{equation}
Here $c_t^i$ denotes the transferable skill representation for agent $i$, and
$z_t^i$ denotes task-specific or agent-specific execution information. This
formulation covers common-skill discovery, hierarchical common/task-specific
skill decomposition, and subgroup-level skill discovery. In this work, we
study semantic, temporally extended, and variable-duration skill discovery for
offline multi-task MARL. The objective is to discover high-level skills that
persist over coherent behavioral phases and terminate at task-dependent event
boundaries, while weak semantic cues are used to improve interpretability and
cross-task transferability.

\section{Method}

\subsection{Overview}

We present a weakly supervised temporal skill discovery framework for offline
multi-task MARL. The framework models a high-level skill as a temporally
extended latent variable that remains active for a variable number of primitive
timesteps. Instead of updating the skill at every timestep or with a fixed
horizon, the high-level policy predicts a skill termination signal. A new skill
is generated only when the current cooperative phase is estimated to terminate;
otherwise, the previous skill is persistently reused by the low-level policy.

Semantic information is introduced as weak supervision for the discovered
skills. Specifically, label functions extract pseudo phase annotations from
offline trajectories, including pseudo boundaries, semantic skill identifiers,
and language-derived skill embeddings. These annotations are not treated as
ground-truth labels. They regularize the high-level representation so that the
learned temporal abstractions are more likely to correspond to interpretable
coordination phases, such as formation advance, focus fire, hit-and-run, and
retreat repositioning.

The framework contains three components. First, weak label functions transform
raw offline trajectories into phase-level supervision. Second, a high-level
skill planner encodes agent histories, predicts skill termination, and
produces the next persistent team skill. Third, a low-level action policy takes
the current persistent skill and agent-level execution representation as input
and predicts primitive actions. During training, pseudo boundaries are used for
teacher-forced skill switching. During zero-shot execution, the learned
termination predictor determines skill switching without accessing label
functions, pseudo labels, or language embeddings.

\subsection{Weak Phase Annotation}

We first augment the offline dataset with weak phase annotations. A label
function maps a short trajectory window to a semantic phase according to
hand-designed behavioral statistics, such as movement ratio, attack ratio,
target concentration, health variation, team spread, distance to enemies, and
unit-type-specific engagement patterns. If exactly one label function is
activated, the window is assigned the corresponding semantic label. If no label
function is activated, the window is marked as abstention. If multiple label
functions are activated, the window is marked as conflict. Abstention and
conflict labels are retained for analysis but excluded from the semantic loss.

Let a trajectory be
$\xi=(s_1,\mathbf{o}_1,\mathbf{a}_1,r_1,\ldots,s_T)$. The label functions
assign a weak label to each local window, and the window-level labels are then
expanded to timesteps. A pseudo boundary is inserted when the valid weak label
changes. This process yields a sequence of candidate skill segments
$\mathcal{S}(\xi)=\{S_m\}_{m=1}^{M}$ with
$S_m=[\ell_m,r_m]$, where $\ell_m$ and $r_m$ denote the starting and ending
timesteps of segment $m$, respectively. For each timestep $t$, the augmented
dataset provides
\begin{equation}
    \tilde{b}_t \in \{0,1\}, \qquad
    \tilde{y}_t \in \{1,\ldots,C\}, \qquad
    \tilde{\mathbf{q}}_t \in \mathbb{R}^{d_q}.
\end{equation}
Here $\tilde{b}_t$ is the pseudo boundary indicator,
$\tilde{y}_t$ is the weak semantic skill label among $C$ candidate labels, and
$\tilde{\mathbf{q}}_t$ is the embedding of the textual skill description with
dimension $d_q$. For a valid segment $S_m$, the label and embedding remain
constant within the segment, i.e., $\tilde{y}_t=\tilde{y}_m$ and
$\tilde{\mathbf{q}}_t=\tilde{\mathbf{q}}_m$ for $t\in[\ell_m,r_m]$.

\subsection{Variable-duration Temporally Extended Skills}

The high-level skill is represented as a team-level latent variable whose
termination is predicted from the trajectory. At timestep $t$, the skill
planner encodes each agent's local history as
\begin{equation}
    \mathbf{h}_{t}^{i}=f_{\theta}^{\mathrm{enc}}(\tau_t^i),
    \qquad i=1,\ldots,n_k,
\end{equation}
where $f_{\theta}^{\mathrm{enc}}$ is the shared history encoder and
$\mathbf{h}_t^i$ is the planner representation of agent $i$. The agent-wise
representations are aggregated into a permutation-invariant team
representation:
\begin{equation}
    \mathbf{u}_t =
    \mathrm{Pool}(\mathbf{h}_{t}^{1},\ldots,\mathbf{h}_{t}^{n_k}).
\end{equation}
In our implementation, $\mathrm{Pool}(\cdot)$ is mean pooling over agents,
although other permutation-invariant aggregation functions can be used.

When a new skill segment starts at $\ell_m$, the high-level planner produces a
team skill
\begin{equation}
    \mathbf{c}_m = g_{\theta}^{c}(\mathbf{u}_{\ell_m}),
\end{equation}
where $g_{\theta}^{c}$ is the skill-generation head and $\mathbf{c}_m$ is the
team-level latent skill for segment $S_m$. The skill remains fixed throughout
the segment:
\begin{equation}
    \mathbf{c}_t = \mathbf{c}_m,
    \qquad \forall t \in [\ell_m,r_m].
\end{equation}
This persistence turns the skill into a temporal abstraction: the high-level
policy determines the phase-level intention, while the low-level policy still
acts at every primitive timestep.

Given the persistent skill, each agent selects an action according to
\begin{equation}
    a_t^i \sim
    \pi_{\theta}^{l}
    (\cdot \mid \tau_t^i, \mathbf{c}_t, \mathbf{z}_t^i),
    \qquad i=1,\ldots,n_k,
\end{equation}
where $\pi_{\theta}^{l}$ is the low-level policy and $\mathbf{z}_t^i$ denotes
the agent-level execution representation inherited from the base
skill-discovery framework. The team skill $\mathbf{c}_t$ captures the shared
high-level intention, whereas $\tau_t^i$ and $\mathbf{z}_t^i$ preserve
agent-specific execution. This formulation allows heterogeneous primitive
actions to be generated under the same team-level temporal abstraction.

\subsection{Skill Termination and Persistent Skill Update}

Since pseudo boundaries are unavailable during execution, the high-level
planner learns a termination predictor. Given the team representation
$\mathbf{u}_t$, the planner outputs a boundary logit and its corresponding
probability:
\begin{equation}
    \ell_t^{b}=f_{\theta}^{b}(\mathbf{u}_t), \qquad
    \beta_t = \sigma(\ell_t^{b}),
\end{equation}
where $f_{\theta}^{b}$ is the boundary head, $\ell_t^b$ is the termination
logit, and $\beta_t$ is the probability of starting a new skill segment. Let
$d_t$ denote the elapsed duration of the current skill. During training, pseudo
boundaries provide a teacher-forced switching signal:
\begin{equation}
    m_t^{\mathrm{train}} =
    \mathbb{I}[t=1] \vee \mathbb{I}[\tilde{b}_t=1],
\end{equation}
where $m_t=1$ indicates that the high-level planner updates the persistent
skill at timestep $t$. During execution, the switching signal is generated by
the learned termination predictor:
\begin{equation}
    m_t^{\mathrm{test}} =
    \mathbb{I}[\beta_t > \delta]
    \cdot \mathbb{I}[d_t \ge d_{\min}]
    \;\;\vee\;\;
    \mathbb{I}[d_t \ge d_{\max}],
\end{equation}
where $\delta$ is the termination threshold, and $d_{\min}$ and $d_{\max}$ are
minimum and maximum duration constraints.

Given a switching signal $m_t$, the persistent skill state is updated as
\begin{equation}
    \mathbf{c}_t =
    m_t\, g_{\theta}^{c}(\mathbf{u}_t)
    + (1-m_t)\,\mathbf{c}_{t-1}.
\end{equation}
Thus, the planner can produce a candidate skill at every timestep for training,
but the low-level policy receives a new skill only when the termination signal
is active. This mechanism separates dense planner supervision from
variable-duration skill execution.

\subsection{Weak Semantic Regularization}

The weak semantic annotations are used to regularize the high-level skill
representation. We attach three heads to the team representation
$\mathbf{u}_t$: a boundary head, a semantic classification head, and a semantic
embedding projection head:
\begin{equation}
    \ell_t^b = f_{\theta}^{b}(\mathbf{u}_t), \qquad
    \boldsymbol{\ell}_t^y = f_{\theta}^{y}(\mathbf{u}_t), \qquad
    \hat{\mathbf{q}}_t = f_{\theta}^{q}(\mathbf{u}_t).
\end{equation}
Here $\boldsymbol{\ell}_t^y \in \mathbb{R}^{C}$ denotes the logits over the
weak semantic skill labels, and $\hat{\mathbf{q}}_t \in \mathbb{R}^{d_q}$ is
the predicted semantic embedding. Let $\Omega$ denote the set of valid
annotated timesteps, excluding abstention and conflict labels. The weak
semantic regularization loss is
\begin{equation}
\begin{aligned}
    \mathcal{L}_{\mathrm{sem}}
    &=
    \lambda_b \mathcal{L}_{\mathrm{boundary}}
    + \lambda_y \mathcal{L}_{\mathrm{skill}}
    + \lambda_q \mathcal{L}_{\mathrm{align}}, \\
    \mathcal{L}_{\mathrm{boundary}}
    &=
    \frac{1}{|\Omega|}
    \sum_{t\in\Omega}
    \mathrm{BCEWithLogits}(\ell_t^b,\tilde{b}_t), \\
    \mathcal{L}_{\mathrm{skill}}
    &=
    \frac{1}{\sum_{t\in\Omega} w_t}
    \sum_{t\in\Omega}
    w_t\, \mathrm{CE}(\boldsymbol{\ell}_t^y,\tilde{y}_t), \\
    \mathcal{L}_{\mathrm{align}}
    &=
    \frac{1}{|\Omega|}
    \sum_{t\in\Omega}
    \left(1-\cos(\hat{\mathbf{q}}_t,\tilde{\mathbf{q}}_t)\right).
\end{aligned}
\end{equation}
The coefficients $\lambda_b$, $\lambda_y$, and $\lambda_q$ balance boundary
prediction, semantic classification, and embedding alignment. The weight
$w_t=1+\alpha\tilde{b}_t$ increases the contribution of semantic
classification at pseudo boundary timesteps, where a new persistent skill is
sampled. Since these heads are applied to the same representation
$\mathbf{u}_t$ that generates $\mathbf{c}_t$, the weak annotations regularize
the control-relevant skill representation rather than an auxiliary branch.

\subsection{Offline Training Objective}

The low-level policy is trained by supervised action reconstruction on offline
trajectories. For a trajectory with segments $\{S_m\}_{m=1}^{M}$, the
segment-normalized action loss is
\begin{equation}
    \mathcal{L}_{\mathrm{act}}
    =
    \sum_{m=1}^{M}
    \frac{1}{|S_m|}
    \sum_{t=\ell_m}^{r_m}
    \sum_{i=1}^{n_k}
    -\log \pi_{\theta}^{l}
    (a_t^i \mid \tau_t^i, \mathbf{c}_m, \mathbf{z}_t^i).
\end{equation}
The factor $1/|S_m|$ avoids over-weighting long segments while still allowing
all primitive timesteps in a segment to update the corresponding persistent
skill.

We combine the action reconstruction loss with value learning, the
self-supervised skill-discovery objective inherited from the base offline
multi-task framework, and weak semantic regularization:
\begin{equation}
    \mathcal{L}
    =
    \mathcal{L}_{\mathrm{act}}
    + \lambda_v \mathcal{L}_{\mathrm{value}}
    + \lambda_{\mathrm{ssl}} \mathcal{L}_{\mathrm{ssl}}
    + \mathcal{L}_{\mathrm{sem}}.
\end{equation}
Here $\mathcal{L}_{\mathrm{value}}$ trains the value function or value mixer
under the offline data distribution, and $\mathcal{L}_{\mathrm{ssl}}$ denotes
the self-supervised representation learning loss used by the base skill
framework. The action and value terms optimize offline control, while
$\mathcal{L}_{\mathrm{sem}}$ encourages the learned temporal abstractions to
align with interpretable cooperative phases.

\subsection{Training and Zero-shot Execution}

During training, the high-level planner first computes candidate team skills,
boundary logits, semantic logits, and semantic embeddings from the offline
batch. The teacher-forced switching signal $m_t^{\mathrm{train}}$ determines
whether the persistent skill is updated or copied from the previous timestep.
The low-level policy receives the resulting persistent skill at each primitive
timestep and is optimized to reconstruct the offline action. The weak semantic
heads are optimized on valid annotated timesteps according to
$\mathcal{L}_{\mathrm{sem}}$.

During zero-shot execution, label functions and semantic annotations are not
used. The policy maintains the persistent skill state recurrently and applies
the learned termination predictor to decide whether to update the high-level
skill:
\begin{equation}
\begin{aligned}
    \mathbf{u}_t &=
    \mathrm{Pool}(f_{\theta}^{\mathrm{enc}}(\tau_t^{1:n_k})),\\
    \beta_t &= \sigma(f_{\theta}^{b}(\mathbf{u}_t)),\\
    m_t &= m_t^{\mathrm{test}},\\
    \mathbf{c}_t &=
    m_t g_{\theta}^{c}(\mathbf{u}_t)+(1-m_t)\mathbf{c}_{t-1},\\
    a_t^i &\sim
    \pi_{\theta}^{l}(\cdot \mid \tau_t^i,\mathbf{c}_t,\mathbf{z}_t^i).
\end{aligned}
\end{equation}
Thus, the policy composes variable-duration temporally extended skills on
unseen tasks without additional interaction, manual segment labels, or
language inputs.
```

## Notes for Revision

- Avoid calling LF outputs ground truth. Use "pseudo boundary", "weak semantic supervision", or "LF-derived annotation".
- If the final paper emphasizes strict decentralized execution, clarify whether the team switch signal is centralized during execution or whether agents share a one-bit switching signal. The current implementation is team-synchronized.
- If segment-level dynamics is not implemented, do not claim it as a core loss. Keep it as optional future extension or ablation.
- The method name is currently descriptive. Replace it with the final paper name if needed.
