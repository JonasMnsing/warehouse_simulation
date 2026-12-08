# Warehouse Operations Simulation with Queue Management

## 1. Problem Statement & Operational Context

> **Problem Statement: A warehouse processes incoming shipments of groceries and frozen goods, each type having a different processing rate. The warehouse has limited queue sizes for both categories, and incoming goods are rejected if the queues are full. Workers can process goods from either queue but follow a greedy approach, selecting the next item from the longest queue. The goal is to simulate the warehouse operations and analyze performance metrics.**

* **Parameters:**
  * Arrival rates for groceries and frozen goods modeled as Poisson processes with average rates $\lambda_g$ and $\lambda_f$, respectively.
  * Processing times for groceries $p_g$ and frozen goods $p_f$ modeled as exponential distributions with different average processing times.
  * Queue sizes: Maximum capacity $Q_g$ for groceries and $Q_f$ for frozen goods.
  * Number of workers $n$, with each worker processing one item at a time.
* **Requirements:**
  * Implement a discrete event simulation (DES) to model incoming shipments, processing times, and queue management over a defined time horizon (e.g., a week).
  * Determine the implications of maximum queue capacities on order fulfillment and the stockout rate of each category.
  * Analyze results using KPIs such as average waiting time in queues, total rejected shipments due to full queues, and utilization rates of workers.

### Operational Interpretation

In a fulfillment center, incoming shipments arrive continuously in two separate receiving zones: **groceries ($g$)** and **frozen goods ($f$)**. A shared workforce of $n$ warehouse workers unloads and processes shipments from both queues:

$$\begin{aligned}
\text{Groceries } \lambda_g &\longrightarrow \boxed{\text{Queue } g \text{ (cap } Q_g\text{)}} \;\searrow \\
&\qquad\qquad\qquad\qquad\qquad \boxed{\text{Shared Worker Pool } (n,\;\text{Greedy LQF})} \longrightarrow \text{Fulfilled} \\
\text{Frozen Goods } \lambda_f &\longrightarrow \boxed{\text{Queue } f \text{ (cap } Q_f\text{)}} \;\nearrow
\end{aligned}$$

When a category's receiving queue reaches capacity ($Q_g$ or $Q_f$), incoming shipments of that category are **rejected (blocked)**. Because rejected shipments fail to enter warehouse inventory, the category **blocking/rejection probability** directly lowers the **order fulfillment rate**.

---

## 2. Mathematical Formulation

### 2.1 System Entities & State Space

Let $\mathcal{C} = \{g, f\}$ denote the two product categories (groceries and frozen goods) operated over a continuous simulation horizon $[0, T]$ (e.g., $T = 168\,\text{hours} = 1\,\text{week}$).

* **Arrival Processes (Rates vs. Inter-Arrival Times):** The number of arriving shipments $N_k(t)$ of category $k \in \mathcal{C}$ in any interval of length $t$ follows an independent Poisson process with rate $\lambda_k > 0$ ($\text{shipments}/\text{hour}$), i.e., $N_k(t) \sim \text{Poisson}(\lambda_k t)$ with $\mathbb{E}[N_k(t)] = \lambda_k t$. Equivalently, the continuous time $\Delta t_k$ between consecutive arrivals is memoryless and exponentially distributed with rate $\lambda_k$ and mean duration $1 / \lambda_k$ ($\text{hours}$):
  $$\Delta t_k \sim \text{Exp}(\lambda_k), \qquad \mathbb{E}[\Delta t_k] = \frac{1}{\lambda_k}$$
* **Processing Times:** Each shipment of category $k \in \mathcal{C}$ requires an independent, memoryless processing duration $S_k$ ($\text{hours}/\text{shipment}$) parameterized directly by its mean $p_k > 0$, which corresponds to a service rate $\mu_k = 1 / p_k$ ($\text{shipments}/\text{hour}$):
  $$S_k \sim \text{Exp}(\mu_k), \qquad \mathbb{E}[S_k] = p_k = \frac{1}{\mu_k}$$
* **Offered Load & Traffic Intensity:** The offered traffic per category $a_k = \lambda_k p_k = \lambda_k / \mu_k$ is **dimensionless** (measured in *Erlangs*) and represents the average number of workers required to serve category $k$ continuously without rejections. The total offered load and nominal traffic intensity are:
  $$a = a_g + a_f = \lambda_g p_g + \lambda_f p_f, \qquad \rho = \frac{a}{n}$$
  Because both queues have finite capacities $Q_g, Q_f < \infty$, a stationary steady state exists even for $\rho \ge 1$.
* **Continuous-Time State Vector:** At time $t \in [0, T]$, the macroscopic state is:
  $$\mathbf{X}(t) = \left(L_g(t),\; L_f(t),\; B_g(t),\; B_f(t)\right)$$
  where:
  * $L_k(t) \in \{0, 1, \dots, Q_k\}$ is the number of category-$k$ shipments **waiting** in queue $k$ (excluding shipments actively in service),
  * $B_k(t) \in \{0, 1, \dots, n\}$ is the number of workers currently processing category-$k$ shipments, with total busy workers $B(t) = B_g(t) + B_f(t) \le n$.
  * **Work conservation:** Whenever any item is waiting, all workers must be busy:
    $$L_g(t) + L_f(t) > 0 \implies B(t) = n$$

### 2.2 Arrival Admission & Rejection Rule

When a shipment $i$ of category $k \in \{g, f\}$ arrives at time $t_i^{\text{arr}}$:
1. **Immediate Service ($B(t^-) < n$):** An idle worker begins processing shipment $i$ immediately ($B_k \leftarrow B_k + 1$, waiting time $W_{q,i} = 0$). No queue slot is consumed.
2. **Enqueue ($B(t^-) = n$ and $L_k(t^-) < Q_k$):** All workers are busy, but queue $k$ has space. Shipment $i$ joins the tail of queue $k$ in FIFO order ($L_k \leftarrow L_k + 1$).
3. **Rejection / Blocking ($B(t^-) = n$ and $L_k(t^-) = Q_k$):** All workers are busy and queue $k$ is at capacity. Shipment $i$ is **rejected** and leaves the system unfulfilled ($N_{\text{rej}, k} \leftarrow N_{\text{rej}, k} + 1$).

### 2.3 Greedy Queue Selection Rule (Longest Queue First)

When a worker completes a shipment of category $k'$ at time $t$ ($B_{k'} \leftarrow B_{k'} - 1$):
* If $L_g(t) = L_f(t) = 0$, the worker becomes idle.
* Otherwise, the worker follows a **Longest Queue First (LQF)** policy and selects the head-of-line item from category $k^*$:
  $$k^* = \begin{cases} g, & \text{if } L_g(t) > L_f(t) \\ f, & \text{if } L_f(t) > L_g(t) \\ \text{tie-breaker}, & \text{if } L_g(t) = L_f(t) > 0 \end{cases}$$
* **Tie-Breaking Rule:** When $L_g(t) = L_f(t) > 0$, the default tie-breaker selects the category whose head-of-line shipment has waited longest. Configurable alternatives (`frozen_first`, `groceries_first`) are supported to study priority bias under tie conditions.

### 2.4 Key Performance Indicators (KPIs)

To avoid initialization bias from an empty warehouse at $t = 0$, all KPIs are evaluated over the post-warmup observation window $[T_{\text{warm}}, T]$ of duration $\Delta T = T - T_{\text{warm}}$. Let $N_{\text{arr}, k}$, $N_{\text{acc}, k}$, and $N_{\text{rej}, k} = N_{\text{arr}, k} - N_{\text{acc}, k}$ denote the counts of arriving, accepted, and rejected category-$k$ shipments arriving in $[T_{\text{warm}}, T]$.

* **Rejection / Stockout Rate:**
  $$\hat{B}_k = \frac{N_{\text{rej}, k}}{N_{\text{arr}, k}} \in [0, 1], \qquad k \in \{g, f\}$$
* **Order Fulfillment Rate:**
  $$\hat{F}_k = 1 - \hat{B}_k = \frac{N_{\text{acc}, k}}{N_{\text{arr}, k}}, \qquad \hat{F}_{\text{total}} = \frac{N_{\text{acc}, g} + N_{\text{acc}, f}}{N_{\text{arr}, g} + N_{\text{arr}, f}}$$
* **Average Waiting Time in Queue (Accepted Shipments):** For accepted shipments $\mathcal{A}_k$ of category $k$ that entered service during observation:
  $$\bar{W}_{q, k} = \frac{1}{|\mathcal{A}_k|} \sum_{i \in \mathcal{A}_k} \left(t_i^{\text{start}} - t_i^{\text{arr}}\right)$$
  alongside 95th-percentile waiting times $W_{q,k,P95}$ and total time $\bar{W}_k = \bar{W}_{q,k} + \bar{S}_k$.

* **Time-Averaged Queue Length & Buffer Occupancy (Exact Continuous-Time Integral):**
  $$\bar{L}_{q, k} = \frac{1}{\Delta T} \int_{T_{\text{warm}}}^{T} L_k(t)\,dt, \qquad \bar{\theta}_k = \frac{\bar{L}_{q, k}}{Q_k}$$
* **Worker Utilization Rate:**
  $$\bar{u} = \frac{1}{n\,\Delta T} \int_{T_{\text{warm}}}^{T} \left(B_g(t) + B_f(t)\right) dt = \bar{u}_g + \bar{u}_f \in [0, 1]$$

---

## 3. Analytical Baselines & Verification Invariants

While the general two-category model with asymmetric processing times ($p_g \neq p_f$) has no simple closed-form formula, any valid simulation must obey exact conservation laws and match closed-form steady-state balance equations in limiting cases. We use these identities as automated verification checks.

### 3.1 Conservation Laws (Valid for All Parameters)
Let $\lambda_{\text{eff}, k} = \lambda_k (1 - B_k)$ denote the **effective arrival rate** of category-$k$ shipments actually admitted into the warehouse (excluding rejected shipments). In steady state:

1. **Flow Conservation:** Average queue occupancy equals the effective arrival rate into the queue multiplied by the average waiting time spent in it:
   $$\mathbb{E}[L_{q, k}] = \lambda_{\text{eff}, k} \, \mathbb{E}[W_{q, k}], \qquad k \in \{g, f\}$$
2. **Work Conservation (Worker Utilization):** Total busy worker hours per hour equal the admitted workload across both categories, divided by the workforce size $n$:
   $$\mathbb{E}[u] = \frac{\lambda_{\text{eff}, g} \, p_g + \lambda_{\text{eff}, f} \, p_f}{n}$$

### 3.2 Closed-Form Limiting Regimes

1. **Single-Category Limit ($\lambda_f = 0$):**
   When only one category arrives, the system state is fully described by the total number of shipments in the warehouse $j \in \{0, 1, \dots, K\}$ with $K = n + Q_g$ (shipments currently in service plus those waiting in queue). Shipments arrive at rate $\lambda_g$, while active workers complete shipments at total rate $\min(j, n)\,\mu_g$ (with $\mu_g = 1 / p_g$).

   In steady state, **detailed balance** requires equal probability flux between adjacent states $j - 1$ and $j$:
   $$\lambda_g \, \pi_{j-1} = \min(j, n)\,\mu_g \, \pi_j \implies \pi_j = \frac{\lambda_g}{\min(j, n)\,\mu_g}\,\pi_{j-1}$$
   Using the dimensionless offered load $a = \lambda_g p_g$ and $\rho = a / n$, iterating from $j = 0$ yields the unnormalized steady-state weights:
   $$w_j = \begin{cases} \dfrac{a^j}{j!}, & 0 \le j \le n \\[8pt] \dfrac{a^n}{n!}\,\rho^{\,j - n}, & n < j \le K \end{cases}, \qquad \pi_j = \frac{w_j}{\sum_{m=0}^{K} w_m}$$
   From $\pi_j$, we obtain exact closed-form benchmarks for any $\rho > 0$:
   $$B_g = \pi_K, \qquad \mathbb{E}[L_{q,g}] = \sum_{j=n+1}^{K} (j - n)\,\pi_j, \qquad \mathbb{E}[W_{q,g}] = \frac{\mathbb{E}[L_{q,g}]}{\lambda_g (1 - \pi_K)}$$

2. **Zero-Capacity Limit ($Q_g = Q_f = 0$):**
   When both queues have zero waiting capacity ($K = n$), arriving shipments never wait ($\mathbb{E}[W_{q,g}] = \mathbb{E}[W_{q,f}] = 0$) and are rejected whenever all $n$ workers are busy. With total dimensionless load $a = \lambda_g p_g + \lambda_f p_f$, the steady-state busy-worker distribution truncates at $j = n$ with weights $w_j = a^j / j!$. Because memoryless Poisson arrivals sample the time-averaged busy probability $\pi_n$, both categories share the exact blocking probability:
   $$B_g = B_f = \pi_n = \frac{a^n / n!}{\sum_{j=0}^{n} a^j / j!}$$

### 3.3 Monte Carlo Confidence Intervals
Because consecutive shipments within a single run experience correlated queue backlogs, uncertainty is quantified across $R$ independent simulation replications (distinct RNG seeds). For any KPI with replication sample mean $\bar{Y}$ and sample standard deviation $s_Y$, the 95% confidence interval is computed via Student-$t$ quantiles:
$$\bar{Y} \pm t_{R-1,\,0.975}\,\frac{s_Y}{\sqrt{R}}$$

---

## 4. Algorithmic Methodology: Discrete-Event Simulation Engine

Instead of advancing time in fixed increments $\Delta t$ (which wastes computation during idle periods and introduces discretization error), we implement a **Discrete-Event Simulation (DES)** in pure Python using `heapq`, `collections.deque`, and `numpy`.

### 4.1 How a Simulation Run Unfolds (Just-in-Time Event Scheduling)

Rather than pre-generating all arrivals for the entire week up front, the engine schedules future events **just in time** as a causal chain reaction from $t = 0$ to the horizon $T$ (e.g., $T = 168\,\text{hours} = 1\,\text{week}$):

1. **Initialization ($t = 0$):** Start with an empty warehouse ($B_g = B_f = 0$, $L_g = L_f = 0$) and schedule only the **first** grocery arrival ($\Delta t_g \sim \text{Exp}(\lambda_g)$) and the **first** frozen arrival ($\Delta t_f \sim \text{Exp}(\lambda_f)$) into the Future Event List.
2. **Next-Event Jump:** Pop the earliest scheduled event from the Future Event List and advance the simulation clock $t$ directly to its timestamp $t_{\text{next}}$. Before changing any queue lengths or worker counts, add the elapsed interval $\Delta t$ to the continuous-time area accumulators (Section 4.3).
3. **State Transition & Dynamic Rescheduling:**
   * **On Shipment Arrival:** Immediately schedule the **next** arrival of that same category at $t + \Delta t_k$ (provided $t + \Delta t_k \le T$). Then process the arriving shipment: assign it to an idle worker if $B_g + B_f < n$ (scheduling its completion event at $t + S_k$), place it into its category queue if space remains ($L_k < Q_k$), or reject it if the queue is full.
   * **On Service Completion:** Free the finishing worker and inspect both queues. If at least one shipment is waiting, select the longer queue (Longest Queue First), remove its oldest shipment, start processing it immediately, and schedule its completion event at $t + S_{k^*}$.
4. **Termination ($t = T$):** Once all remaining events exceed $T$, the Future Event List drains naturally to zero, the final time-integral flush runs up to $T$, and all KPIs are evaluated over the post-warmup window $[T_{\text{warm}}, T]$.

### 4.2 Choice of Data Structures

* **Future Event List — Binary Min-Heap (`heapq`):** A binary min-heap keeps the chronologically earliest future event at the root at all times. Extracting the next event (`heappop`) and inserting newly generated arrival or completion events (`heappush`) each take $\mathcal{O}(\log N_{\text{events}})$ time, avoiding the $\mathcal{O}(N \log N)$ overhead of repeatedly re-sorting a list. Events are stored as `(event_time, sequence_id, event_type)` tuples so simultaneous timestamps break ties deterministically via `sequence_id`.
* **Category Waiting Queues — Double-Ended Queues (`collections.deque`):** Unlike a standard Python `list`, where removing the front item (`pop(0)`) shifts all remaining elements in memory ($\mathcal{O}(|Q_k|)$), `collections.deque` supports appending newly arrived shipments at the tail (`append`), popping the oldest shipment from the head (`popleft`), and querying `len(queue_k)` for the greedy LQF check in $\mathcal{O}(1)$ time.

| Event Type | Trigger | State Transition | Complexity |
| :--- | :--- | :--- | :--- |
| `ARRIVAL_GROCERIES` | Poisson process $\lambda_g$ | Schedule next grocery arrival; start service if $B < n$, else enqueue in `queue_g` if $L_g < Q_g$, else reject ($N_{\text{rej}, g}\mathrel{+}= 1$). | $\mathcal{O}(\log N_{\text{events}})$ |
| `ARRIVAL_FROZEN` | Poisson process $\lambda_f$ | Schedule next frozen arrival; start service if $B < n$, else enqueue in `queue_f` if $L_f < Q_f$, else reject ($N_{\text{rej}, f}\mathrel{+}= 1$). | $\mathcal{O}(\log N_{\text{events}})$ |
| `SERVICE_COMPLETE` | Worker finishes item of type $k'$ | Decrement $B_{k'}$; if $\max(L_g, L_f) > 0$, select longest queue $k^*$, pop its oldest item in $\mathcal{O}(1)$, increment $B_{k^*}$, schedule its completion. | $\mathcal{O}(\log N_{\text{events}})$ |

### 4.3 Exact Continuous-Time Area Integration

Because events occur at irregular timestamps, averaging queue lengths or busy workers across event counts would bias the results. Instead, before every state update at $t_{\text{next}}$, we integrate the piecewise-constant state trajectories over the observed overlap $\Delta t = \max(0,\, t_{\text{next}} - \max(t, T_{\text{warm}}))$:
$$\text{area}_{q, k} \mathrel{+}= L_k \cdot \Delta t, \qquad \text{area}_{b, k} \mathrel{+}= B_k \cdot \Delta t$$
At $t = T$, a final flush covers $[t_{\text{last}}, T]$, yielding exact time-averaged queue lengths $\bar{L}_{q,k} = \text{area}_{q,k} / \Delta T$ and worker utilization $\bar{u} = (\text{area}_{b,g} + \text{area}_{b,f}) / (n\,\Delta T)$.

---

## 5. Experimental Analysis & Alignment with Requirements

To address all problem requirements systematically, `notebooks/case_2_warehouse_sim.ipynb` evaluates the simulated warehouse across multi-replication Monte Carlo experiments (25 independent 1-week runs per configuration with 24-hour warm-up):

1. **Multi-Day Horizon & Queue Dynamics:** Tracks continuous-time queue occupancy $L_g(t)$ and $L_f(t)$ over a 1-week horizon ($168\,\text{h}$) to verify warm-up convergence and visualize how peak arrival bursts saturate the smaller frozen buffer $Q_f$.
2. **Impact of Queue Capacities $(Q_g, Q_f)$ on Fulfillment & Stockout Rates:**
   * *Frozen buffer sizing ($Q_f$ sweep):* Increasing $Q_f$ substantially lowers the frozen stockout rate and raises order fulfillment, but increases average waiting time $\bar{W}_{q,f}$ (creating cold-chain dwell risk for frozen shipments).
   * *Cross-category LQF coupling ($Q_g$ sweep):* Expanding the grocery buffer $Q_g$ while keeping $Q_f$ fixed reduces grocery rejections, but **increases frozen stockouts**: under the greedy Longest Queue First rule, a longer grocery queue ($L_g > Q_f$) continuously captures freed workers, causing the bounded frozen queue to fill up and reject incoming shipments.
3. **KPI Trade-Offs & Workforce Sizing ($n$ sweep):** Evaluates average waiting times ($\bar{W}_{q,g}, \bar{W}_{q,f}$), total rejected shipments, and worker utilization ($\bar{u}$) across staffing levels $n \in \{2, \dots, 7\}$ relative to the total offered load $a = \lambda_g p_g + \lambda_f p_f$, identifying the minimal team size needed to keep stockout rates low without excessive idle worker capacity.
