# ManExMa Level 1 — AI Agent for Profit Maximisation

A Reinforcement Learning agent trained to manage a simulated manufacturing business over a 12-month planning horizon. The agent accepts customer orders, configures machines, assigns staff, and manages a factory budget — all with the goal of maximising net profit.

**Best inference result: Starting budget €300,000 → Final balance €10,519,345 (+3,407% ROI)**

---

## What This Project Does

The agent plays ManExMa Level 1, a serious game simulating a small manufacturing company. Each month:

- 2–3 customer orders arrive, each requiring processing across up to four departments
- The agent decides which orders to accept, what priority to assign them, and (quarterly) which machines to buy and which staff to hire
- Revenue is earned only when an order is fully completed — late deliveries incur a 15% per week penalty
- The goal is to maximise net profit over 12 months starting from a €300,000 budget

The agent uses **Maskable Proximal Policy Optimisation (Maskable PPO)** from the `sb3-contrib` library. The "maskable" extension prevents the agent from ever selecting illegal actions (e.g. buying a machine it cannot afford, assigning an Apprentice to a Profi machine).

---

## Repository Structure

```
├── environment.py          # The Gymnasium simulation environment (ManExMa Level 1)
├── orders_generator.py     # Generates customer orders from CSV product data
├── inference.py            # Run the trained agent through a 12-month simulation
├── ppo_manexma_max2_profit.zip   # Trained model weights (required for inference)
├── Auftragsdaten.xlsx - Produktliste.csv     # Product catalogue
├── Auftragsdaten.xlsx - Kundenliste.csv      # Customer list
├── Auftragsdaten.xlsx - Produktstruktur.csv  # Bill of Materials + process routing
├── json_outputs/           # Created automatically — monthly JSON payloads
└── manexma_inference.log   # Created automatically — full decision log
```

---

## File Descriptions

### `environment.py`
The core simulation. Implements the ManExMa Level 1 game as a [Gymnasium](https://gymnasium.farama.org/) environment.

- Manages the factory state: 8 machine slots across 4 departments (Laser, Biegen, Rohrbiegen, Schweissen)
- Processes production each month: scrap-adjusted throughput, machine OPEX, late penalties
- Enforces all game constraints via action masking
- Generates the JSON payload sent to the serious game frontend after each step
- **Do not run this file directly.** It is imported by the other scripts.

Key class: `ManExMaEnv`

Key method: `step(action)` — advances the simulation by one month and returns the next observation, reward, and JSON payload.

---

### `orders_generator.py`
Reads the three CSV data files and generates randomised customer orders each month.

- Selects a random product and customer
- Calculates a batch-aligned quantity within the product's bounds
- Computes the exact processing time required per department using tier-specific process time tables from the source data
- Derives the sales price from the Bill of Materials base cost × 1.80 margin
- Assigns a random delivery deadline (14–28 days)
- **Do not run this file directly.** It is imported by `environment.py`.

Key class: `OrderGenerator`

Key method: `generate_orders(year, num_orders, is_start)` — returns a list of order dictionaries.

---

### `inference.py`
Loads the trained model and runs a single 12-month inference episode.

- Prints a month-by-month table showing budget, orders accepted/completed, queue depth, and reward
- Saves one JSON file per month to `json_outputs/`
- Writes a full decision log to `manexma_inference.log`
- **This is the file you run.**

---

## Requirements

```
Python >= 3.9
gymnasium
stable-baselines3
sb3-contrib
numpy
pandas
```

Install all dependencies:

```bash
pip install gymnasium stable-baselines3 sb3-contrib numpy pandas
```

---

## How to Run Inference

1. Make sure the trained model file `ppo_manexma_v6.zip` is in the same directory as the scripts.
2. Make sure the three CSV data files are in the same directory.
3. Run:

```bash
python inference.py
```

You will see a table like this printed to the terminal:

```
Month  |          Budget | Accepted | Completed | Queue |   Reward
--------------------------------------------------------------------
01     |     €90,770.00 |        2 |         0 |     2 |   0.8228
02     |    €452,174.75 |        0 |         0 |     2 |   0.0815
03     |    €591,161.51 |        1 |         1 |     0 |   0.5780
...
==============================================
             SIMULATION ENDED
==============================================
Starting Budget:       €  300,000.00
Final Account Balance: €10,519,344.53
Total Orders Accepted: 29
Total Orders Completed:29
Strategy Result:       SUCCESS  +€10,219,344.53
```

After the run completes:
- `json_outputs/month_01_output.json` through `month_12_output.json` contain the structured decisions for each month
- `manexma_inference.log` contains the full detailed log of every decision, calculation, and constraint check

---

## Output JSON Format

Each monthly JSON file contains the orders accepted and the machine slot changes made that month.

```json
{
    "information": {
        "messageId": "3",
        "timestamp": "2026-04-18T16:47:55Z",
        "source": "AI-agent",
        "target": "seriousGame",
        "type": "sensorData"
    },
    "payload": {
        "acceptedorders": [
            { "orderId": "2025-0008", "priority": "1" }
        ],
        "machineSlots": [
            {
                "processType": "Rohrbiegen",
                "slotNr": 1,
                "assignedMachineType": "Advanced",
                "assignedWorkerType": "Azubi",
                "assignedWorker": "Mia Reimers"
            }
        ]
    }
}
```

**Notes:**
- `machineSlots` only contains slots where something **changed** this month compared to the previous month
- On non-reconfiguration months (2, 4, 5, 7, 8, 10, 11), `machineSlots` is always empty `[]`
- `priority` is a string from `"1"` (processed first) to `"5"` (processed last)

---

## How Training Works (Overview)

If you want to retrain the model from scratch or continue training from the checkpoint, the training script is not included in this repository, but the setup is straightforward using Stable Baselines 3:

```python
from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from environment import ManExMaEnv

def mask_fn(env): return env.valid_action_mask()

env   = ActionMasker(ManExMaEnv(), mask_fn)
model = MaskablePPO("MlpPolicy", env, verbose=1,
                    learning_rate=0.0001,
                    vf_coef=1.0,
                    ent_coef=0.01)

model.learn(total_timesteps=2_000_000)
model.save("ppo_manexma_max2_profit")
```

To continue from the existing checkpoint:

```python
model = MaskablePPO.load("ppo_manexma_max2_profit", env=env)
model.learn(total_timesteps=500_000, reset_num_timesteps=False)
model.save("ppo_manexma_max2_profit")
```

---

## Game Constraints Enforced

| Constraint | Rule |
|---|---|
| Machine tiers | Basic €50k, Advanced €100k, Profi €200k. Deducted immediately. |
| Profi requires Geselle | Apprentice (Azubi) cannot be assigned to a Profi machine |
| Reconfiguration timing | Machine and staff changes only at Month 1 and Months 3, 6, 9. Month 12 excluded. |
| Budget constraint | No machine purchase allowed if it would push budget below €0 after wages |
| Department isolation | Each department processes its own work only |
| Late penalty | 15% of sales price per complete overdue week |
| Order availability | 2–4 orders at game start, 2–3 per interval |
| Empty slot | No worker can be placed without a machine in the same slot |

---

## Key Design Decisions

**No material cost in Level 1.** Order acceptance has no immediate budget impact. The budget is only affected by wages, machine running costs (OPEX), and late delivery penalties.

**No random events in Level 1.** Machine failures, performance degradation, and staff absences belong to Level 2. The Level 2 infrastructure is preserved in `environment.py` and can be enabled by setting `EVENTS_ENABLED = True`.

**Throughput ratios are data-grounded.** Machine speed multipliers are derived directly from the process time tables in the source data, not assumed. Biegen is correctly modelled as having identical throughput across all tiers.

**Reward shaping.** Three shaping terms are added to the base reward:
- **S1** — small bonus proportional to budget health (capped at 0.1 per step)
- **S2** — escalating penalty when budget falls below 20% of starting value
- **S3** — penalty for any machine slot that has a machine but no staff assigned

---

## Results

| Run | Final Balance | Net Profit | Orders | Outcome |
|---|---|---|---|---|
| Run 1 | €10,339,654 | +€10,039,654 | 29/29 | SUCCESS |
| Run 2 | €10,519,345 | +€10,219,345 | 29/29 | SUCCESS |
| Run 3 | €4,273,197 | +€3,973,197 | 25/25 | SUCCESS |

All three runs completed the full 12-month horizon without bankruptcy.

---

## Known Limitations

- **Late penalties are high.** Typically 40–55% of gross revenue is returned as penalties. The agent has not yet fully learned to avoid accepting orders that will overload department capacity.
- **Biegen bottleneck.** Large orders frequently require more Biegen hours than the factory can provide in one month, causing spillover and penalty accumulation.
- **Cross-run variance.** Results vary between runs due to random order draws and the policy not yet being fully converged.

---

## Project Documentation

A full technical report (`ManExMa_Report_v2.docx`) is included in the repository. It covers:
- Problem statement and MDP formulation
- All constraints and their implementation
- Every issue identified during development and how it was resolved
- Training history and diagnostics
- How orders are generated and how the JSON output is structured
