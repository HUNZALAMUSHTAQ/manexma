import numpy as np
import gymnasium as gym
from gymnasium import spaces
import random
import math
import logging
from datetime import datetime
from orders_generator import OrderGenerator
# =============================================================================
# LOGGING SETUP
# =============================================================================
# Two loggers are used:
#   "manexma"        -- human-readable narrative log (INFO level)
#   "manexma.detail" -- full numerical detail log    (DEBUG level)
#
# Call configure_logging() once before creating the environment.
# During training (no call made) all log calls are silent no-ops.
# =============================================================================
def configure_logging(log_file="manexma_run.log", console=True, level=logging.DEBUG):
    """
    Attach file and/or console handlers to the manexma logger hierarchy.

    Parameters
    ----------
    log_file : str or None  -- path to log file; None disables file output
    console  : bool         -- also stream to stdout
    level    : int          -- logging.DEBUG shows all detail; logging.INFO summaries only
    """
    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%H:%M:%S"
    )
    root = logging.getLogger("manexma")
    root.setLevel(level)
    root.handlers.clear()
    if log_file:
        fh = logging.FileHandler(log_file, mode='w', encoding='utf-8')
        fh.setFormatter(fmt)
        root.addHandler(fh)
    if console:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        root.addHandler(ch)
    return root


# =============================================================================
# ManExMaEnv  --  Level 1 (Process Design)
# =============================================================================
# Gymnasium environment implementing ManExMa Level 1 as a finite-horizon MDP.
#
# MDP tuple: M = <S, A, P, R, gamma, T>
#   S     -- observation vector (shape 28, see _get_obs)
#   A     -- MultiDiscrete action vector (26 sub-actions, see __init__)
#   P     -- transition: production, wages, OPEX, late penalties (see step)
#   R     -- net profit per step / 500,000  +  budget-health shaping
#   gamma -- 1.0  (undiscounted; goal is maximum year-end profit)
#   T     -- 12 monthly steps
#
# Level 1 design decisions:
#   - No material cost mechanism: order acceptance has no budget impact.
#   - No random events: machine failures, degradation, and staff absence
#     belong to Level 2 and are not present here.
#   - Observation vector is 28 elements (no event flags needed).
#
# Sources referenced throughout:
#   [GL]  Szenariodaten.xlsx -- Global Parameter
#   [ML]  Maschinentabelle_Laserschneiden
#   [MB]  Maschinentabelle_Biegen
#   [MR]  Maschinentabelle_Rohrbiegen
#   [MS]  Maschinentabelle_Schweissen
#   [PL]  Auftragsdaten.xlsx -- Produktliste
#   [SC]  Szenariodaten.xlsx -- Start Configuration
#   [PE]  Szenariodaten.xlsx -- Personalkategorie
# =============================================================================
class ManExMaEnv(gym.Env):

    def __init__(self):
        super().__init__()

        # =====================================================================
        # 1. GLOBAL CONSTRAINTS  [GL]
        # =====================================================================
        # [GL] Finite time horizon: 12 monthly steps per episode
        self.TIME_HORIZON = 12

        # [GL] Starting budget: EUR 300,000
        self.INITIAL_BUDGET = 300_000.0

        # [GL / ASSUMPTION] 160 working hours/month x 3600 s/h = 576,000 s
        self.MONTHLY_SECONDS = 160 * 3600   # 576,000 s

        # [GL] 8 machine slots total, 2 per department
        self.NUM_SLOTS = 8

        # [GL] Maximum orders observable per step (action space dimension)
        self.MAX_ORDERS = 5

        # =====================================================================
        # 2. DEPARTMENTS  [ML/MB/MR/MS]
        # =====================================================================
        # DEPT_NAMES must match the ASCII keys used in orders_generator.py
        # ("Schweissen" without the German sharp-s character)
        self.DEPT_NAMES    = ["Laser", "Biegen", "Rohr", "Schweissen"]
        self.SLOT_DEPT_MAP = [0, 0, 1, 1, 2, 2, 3, 3]   # slot -> dept index
        self.MACHINE_IDS   = ["L1","L2","B1","B2","R1","R2","S1","S2"]

        # =====================================================================
        # 3. MACHINE DATA  [ML/MB/MR/MS]
        # =====================================================================

        # Investment costs (CAPEX) -- deducted immediately upon purchase [GL]
        # Basic = EUR 50k, Advanced = EUR 100k, Profi = EUR 200k
        self.COST_MACHINE = {0: 0, 1: 50_000, 2: 100_000, 3: 200_000}

        # Scrap rates -- Basic 1.0%, Advanced 0.5%, Profi 0.1%
        # Applied as: Q_good = Q_input x (1 - scrap_rate)
        self.M_SCRAP = {0: 0.0, 1: 0.01, 2: 0.005, 3: 0.001}

        # Hourly operating costs (OPEX) = Maschinenstundensatz + Energiekostensatz
        # Outer key = dept index, inner key = machine tier
        # [ML/MB/MR/MS] Values taken directly from source machine tables.
        # NOTE: The game spec mentions "Machine Running Costs/day: Basic ~7200".
        # This figure refers to approximate monthly cost, not daily.
        # (62.31/h x 160h/month = ~9970/month for Laser Basic; ~7200 is the
        # rough average across departments.) The hourly table values below are
        # the authoritative source and are used for all OPEX calculations.
        self.M_HOURLY_OPEX = {
            0: {0: 0.0, 1: 62.31, 2: 81.00,  3: 121.50},  # Laser   [ML]
            1: {0: 0.0, 1: 18.38, 2: 23.89,  3:  35.84},  # Biegen  [MB]
            2: {0: 0.0, 1: 41.36, 2: 45.96,  3:  68.94},  # Rohr    [MR]
            3: {0: 0.0, 1: 27.50, 2: 35.75,  3:  53.63},  # Schweissen [MS]
        }

        # Machine throughput ratios -- derived from source process time data.
        # No assumed speed multiplier.  Basic tier = 1.0 baseline.
        #
        # Laser:      cutting speeds near-identical across tiers for the
        #             thickness range in the product catalogue -> 1:1:1
        # Biegen:     60 s/piece for ALL tiers -> 1:1:1
        # Rohrbiegen: Basic 225 s/pc, Advanced 165 s/pc, Profi 105 s/pc
        #             -> ratios 1 : 225/165 : 225/105 = 1 : 1.3636 : 2.1429
        # Schweissen: Basic 360 s/pc, Advanced 180 s/pc, Profi 90 s/pc
        #             -> ratios 1 : 2 : 4  (directly from source table)
        self.M_THROUGHPUT = {
            0: {0: 0.0, 1: 1.0,    2: 1.0,    3: 1.0   },  # Laser
            1: {0: 0.0, 1: 1.0,    2: 1.0,    3: 1.0   },  # Biegen
            2: {0: 0.0, 1: 1.0,    2: 1.3636, 3: 2.1429},  # Rohrbiegen
            3: {0: 0.0, 1: 1.0,    2: 2.0,    3: 4.0   },  # Schweissen
        }

        # Minimum staff required per machine tier [ML/MB/MR/MS]
        # Basic(1) -> Azubi(1), Advanced(2) -> Azubi(1), Profi(3) -> Geselle(2)
        self.MIN_STAFF_FOR_MACHINE = {0: 0, 1: 1, 2: 1, 3: 2}

        # =====================================================================
        # 4. PERSONNEL DATA  [PE]
        # =====================================================================

        # Monthly employer costs (Arbeitgeberkosten/Monat)
        # 0=None, 1=Azubi, 2=Geselle, 3=Meister, 4=Leiharbeiter
        self.COST_STAFF = {0: 0, 1: 1_560, 2: 4_550, 3: 6_500, 4: 4_550}

        # Staff speed: uniform 1.0 for all types.
        # No source table provides numerical speed values per staff category.
        # Staff differentiation comes from error rates and wages only.
        self.SPEED_STAFF = {0: 0.0, 1: 1.0, 2: 1.0, 3: 1.0, 4: 1.0}

        # Staff error (defect) rates [PE]
        # Azubi 10%, Geselle 3%, Meister 1%, Leiharbeiter 1%
        self.S_ERR = {0: 0.0, 1: 0.10, 2: 0.03, 3: 0.01, 4: 0.01}

        # =====================================================================
        # 5. ORDER / FINANCIAL CONSTRAINTS  [PL]
        # =====================================================================

        # Late delivery penalty: 15% of sales price per complete overdue week [PL]
        self.PENALTY_RATE_WEEKLY = 0.15

        # =====================================================================
        # 6. ACTION SPACE  [MDP]
        # =====================================================================
        # Combined MultiDiscrete action vector (26 sub-actions total):
        #   For each of MAX_ORDERS orders:
        #     accept   in {0=Reject, 1=Accept}    -> 2 values
        #     priority in {0..4} -> stored as 1..5 -> 5 values
        #   For each of NUM_SLOTS slots:
        #     machine_tier in {0=Remove, 1=Basic, 2=Advanced, 3=Profi} -> 4 values
        #     staff_type   in {0=None..4=Leiharbeiter}                  -> 5 values
        # Total: (2+5)x5 + (4+5)x8 = 10 + 16 = 26 sub-actions
        #
        # Machine/staff sub-actions are only applied at Month 1 and Months 3, 6, 9.
        # Month 12 is excluded: it is the last step and machines bought there
        # deliver zero production benefit before the episode ends.
        self.action_space = spaces.MultiDiscrete(
            [2, 5] * self.MAX_ORDERS +   # accept + priority per order
            [4, 5] * self.NUM_SLOTS      # machine tier + staff type per slot
        )

        # =====================================================================
        # 7. OBSERVATION SPACE
        # =====================================================================
        # Level 1 observation vector (28 elements):
        #   [0]       month / 12                                  (1)
        #   [1]       budget / INITIAL_BUDGET                     (1)
        #   [2..17]   slots.flatten()  8 slots x [machine, staff] (16)
        #   [18..27]  orders  5 x [deadline/30, sales_price/1e5]  (10)
        # Total: 1+1+16+10 = 28
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(28,), dtype=np.float32
        )

        # =====================================================================
        # 8. ORDER GENERATOR  [PL/KL/PS]
        # =====================================================================
        self.generator = OrderGenerator(
            'Auftragsdaten.xlsx - Produktliste.csv',
            'Auftragsdaten.xlsx - Kundenliste.csv',
            'Auftragsdaten.xlsx - Produktstruktur.csv'
        )

        # =====================================================================
        # 9. LOGGERS
        # =====================================================================
        self._log = logging.getLogger("manexma")          # narrative (INFO)
        self._dbg = logging.getLogger("manexma.detail")   # numerical detail (DEBUG)

    # =========================================================================
    # RESET
    # =========================================================================
    def reset(self, seed=None, options=None):
        """
        Reset environment to initial state for a new episode.

        [SC] Start Configuration:
          Slot 0 (L1 - Laserschneiden) : Basic(1) + Geselle(2)
          Slot 2 (B1 - Biegen)         : Basic(1) + Azubi(1)
          Slot 4 (R1 - Rohrbiegen)     : Basic(1) + Azubi(1)
          Slot 6 (S1 - Schweissen)     : Basic(1) + Meister(3)
          All secondary slots (1,3,5,7): empty [machine=0, staff=0]

        [GL] Starting budget: EUR 300,000.  Starting month: 1.
        [GL] Initial orders: 2 <= N <= 4  (game start)
        """
        super().reset(seed=seed)

        self.month  = 1
        self.budget = self.INITIAL_BUDGET

        # slots[i] = [machine_tier, staff_type]
        self.slots = np.zeros((self.NUM_SLOTS, 2), dtype=int)
        self.slots[0] = [1, 2]   # Laser:      Basic + Geselle
        self.slots[2] = [1, 1]   # Biegen:     Basic + Azubi
        self.slots[4] = [1, 1]   # Rohrbiegen: Basic + Azubi
        self.slots[6] = [1, 3]   # Schweissen: Basic + Meister

        self.accepted_orders = []

        # [GL] 2-4 orders at game start
        self.current_orders = self.generator.generate_orders(
            2025, random.randint(2, 4), is_start=True
        )

        # ── Reset log ────────────────────────────────────────────────────────
        self._log.info("=" * 68)
        self._log.info("EPISODE RESET -- new 12-month simulation started (Level 1)")
        self._log.info(f"  Starting budget : EUR {self.budget:>12,.2f}")
        m_names = {0:"Empty",1:"Basic",2:"Advanced",3:"Profi"}
        w_names = {0:"--",1:"Azubi",2:"Geselle",3:"Meister",4:"Leiharbeiter"}
        self._log.info("  Initial factory configuration:")
        for i in range(self.NUM_SLOTS):
            m, w = self.slots[i]
            dept = self.DEPT_NAMES[self.SLOT_DEPT_MAP[i]]
            self._log.info(f"    Slot {i} ({self.MACHINE_IDS[i]}/{dept}): "
                           f"machine={m_names[m]}, staff={w_names[w]}")
        self._log.info(f"  Initial orders: {len(self.current_orders)}  "
                       f"[constraint: 2 <= N <= 4]")
        for o in self.current_orders:
            self._log.info(f"    {o['id']} | {o['product_id']} | "
                           f"qty={o['quantity']} | "
                           f"EUR {o['sales_price']:,.2f} | "
                           f"deadline={o['deadline']}d")
        self._log.info("=" * 68)

        return self._get_obs(), {}

    # =========================================================================
    # CAPACITY COMPUTATION
    # =========================================================================
    def compute_capacity(self, dept):
        """
        Compute total effective processing capacity [seconds] for department dept.

        Formula per active slot:
          throughput = M_THROUGHPUT[dept][machine]   (from source process time data)
          error      = M_SCRAP[machine] + S_ERR[staff]
          capacity   = MONTHLY_SECONDS x throughput x (1 - error)

        M_THROUGHPUT is derived directly from process time ratios in the machine
        tables (see __init__ for derivation). No assumed speed multiplier.
        Staff speed is uniform 1.0 -- differentiation via error rates only.
        """
        total = 0.0
        for i in range(self.NUM_SLOTS):
            if self.SLOT_DEPT_MAP[i] != dept:
                continue
            m, w = self.slots[i]
            if m == 0 or w == 0:
                continue
            throughput = self.M_THROUGHPUT[dept][m]
            error      = self.M_SCRAP[m] + self.S_ERR[w]
            capacity   = self.MONTHLY_SECONDS * throughput * (1.0 - error)
            total += capacity
        return total

    # =========================================================================
    # STEP
    # =========================================================================
    def step(self, action):
        """
        Advance the simulation by one month.

        Action vector layout (26 sub-actions):
          [0..9]  : order actions -- [accept(0/1), priority(0-4)] x 5
          [10..25]: slot actions  -- [machine(0-3), staff(0-4)]   x 8
                    (only applied on reconfiguration months: 1, 3, 6, 9)

        Returns
        -------
        obs        : np.ndarray  shape (28,)
        reward     : float
        terminated : bool  (budget < 0)
        truncated  : bool  (month > 12)
        info       : dict  (json_payload)
        """
        m_names = {0:"Empty",1:"Basic",2:"Advanced",3:"Profi"}
        w_names = {0:"--",1:"Azubi",2:"Geselle",3:"Meister",4:"Leiharbeiter"}

        self._log.info("")
        self._log.info("=" * 68)
        self._log.info(f"  MONTH {self.month:02d}  |  Budget: EUR {self.budget:>12,.2f}")
        self._log.info("=" * 68)

        idx = 0

        # Snapshot of slot state BEFORE any reconfiguration this step.
        # Used by generate_json_payload to emit only changed slots.
        prev_slots = self.slots.copy()

        # ─────────────────────────────────────────────────────────────────────
        # A. ORDER ACCEPTANCE  (every month)
        # ─────────────────────────────────────────────────────────────────────
        # Order acceptance has no immediate budget impact.
        # Budget is only affected by wages, OPEX, and late penalties.
        self._log.info("")
        self._log.info("-- A. ORDER ACCEPTANCE --------------------------------------")
        self._log.info(f"   Available this month: {len(self.current_orders)} orders  "
                       f"[constraint: 2 <= N <= 3 (or 2-4 at start)]")

        accepted_now = []

        for i in range(self.MAX_ORDERS):
            acc  = action[idx]
            prio = action[idx + 1]
            idx += 2

            if i >= len(self.current_orders):
                self._dbg.debug(f"   Order slot {i}: no order -- skipped")
                continue

            o        = self.current_orders[i]
            decision = "ACCEPT" if acc == 1 else "REJECT"

            self._log.info(f"   Order {o['id']} | {o['product_id']} | "
                           f"qty={o['quantity']} | "
                           f"EUR {o['sales_price']:,.2f} | "
                           f"deadline={o['deadline']}d")
            self._log.info(f"   Dept requirements:")
            for d, s in o['dept_requirements'].items():
                self._log.info(f"     {d:<12}: {s:>10,.1f} s = {s/3600:.2f} h")
            self._log.info(f"   Decision: {decision} | priority={prio+1}")

            if acc == 1:
                o['priority'] = prio + 1
                self.accepted_orders.append(o)
                accepted_now.append(o)

        self._log.info(f"   Summary: {len(accepted_now)} accepted, "
                       f"{len(self.current_orders)-len(accepted_now)} rejected")

        # ─────────────────────────────────────────────────────────────────────
        # B. MACHINE & STAFF UPDATES  (quarterly only)
        # ─────────────────────────────────────────────────────────────────────
        # [GL] Reconfiguration allowed at Month 1 and Months 3, 6, 9.
        # Month 12 is excluded: it is the final step and any machine purchased
        # there would never contribute to production (game ends after this step).
        self._log.info("")
        self._log.info("-- B. FACTORY RECONFIGURATION --------------------------------")
        is_reconfig = (self.month == 1 or
                       (self.month % 3 == 0 and self.month < self.TIME_HORIZON))
        self._log.info(f"   Reconfiguration allowed: {is_reconfig}  "
                       f"(month={self.month})")

        capex_total = 0.0

        if is_reconfig:
            for i in range(self.NUM_SLOTS):
                m_new = action[idx]
                s_new = action[idx + 1]
                idx  += 2

                m_old, s_old = int(self.slots[i][0]), int(self.slots[i][1])
                dept = self.DEPT_NAMES[self.SLOT_DEPT_MAP[i]]

                self._log.info(f"   Slot {i} ({self.MACHINE_IDS[i]}/{dept}): "
                               f"current=[{m_names[m_old]},{w_names[s_old]}] "
                               f"requested=[{m_names[m_new]},{w_names[s_new]}]")

                # CONSTRAINT: Profi requires at least Geselle
                min_req = self.MIN_STAFF_FOR_MACHINE[m_new]
                if s_new != 0 and s_new < min_req:
                    self._log.info(
                        f"   BLOCKED -- staff constraint: "
                        f"{m_names[m_new]} requires min staff={min_req} "
                        f"({w_names[min_req]}), got {w_names[s_new]}")
                    continue

                # CONSTRAINT: budget must not go below 0 for machine purchase.
                # Wages are deducted later in Section C, so the budget check
                # also reserves enough to cover this month's wages -- preventing
                # a scenario where a valid-looking purchase leaves the factory
                # unable to pay staff, causing immediate bankruptcy.
                machine_cost = self.COST_MACHINE[m_new]
                if m_new != m_old:
                    monthly_wages = sum(
                        self.COST_STAFF[int(self.slots[j][1])]
                        for j in range(self.NUM_SLOTS)
                        if int(self.slots[j][1]) > 0
                    )
                    if self.budget - machine_cost - monthly_wages < 0:
                        self._log.info(
                            f"   BLOCKED -- budget constraint: "
                            f"EUR {machine_cost:,} + wages EUR {monthly_wages:,} "
                            f"would push budget to "
                            f"EUR {self.budget - machine_cost - monthly_wages:,.2f}. "
                            f"Staff change still applied.")
                        self.slots[i][1] = s_new
                        continue
                    self._log.info(
                        f"   Purchasing {m_names[m_new]}: cost=EUR {machine_cost:,}  "
                        f"(wages buffer=EUR {monthly_wages:,} reserved)")
                    self.budget   -= machine_cost
                    capex_total   += machine_cost
                    self.slots[i][0] = m_new

                old_s = self.slots[i][1]
                self.slots[i][1] = s_new
                if s_new != old_s:
                    self._log.info(
                        f"   Staff: {w_names[old_s]} -> {w_names[s_new]}  "
                        f"(wage EUR {self.COST_STAFF[s_new]:,}/month)")

            self._log.info(f"   Total CAPEX this quarter: EUR {capex_total:,.2f}")
        else:
            idx += 16
            self._log.info("   No changes (not a reconfiguration month)")

        # Orphan penalty: any slot with a machine but no staff produces nothing.
        # Computed here (after Section B finalises slot state) and applied in
        # Section E so all reward terms stay in one place.
        orphan_slots = [
            i for i in range(self.NUM_SLOTS)
            if int(self.slots[i][0]) > 0 and int(self.slots[i][1]) == 0
        ]
        orphan_penalty = sum(
            self.COST_MACHINE[int(self.slots[i][0])] / 500_000.0
            for i in orphan_slots
        )
        if orphan_slots:
            self._log.info(
                f"   Orphan slots (machine, no staff): "
                f"{[self.MACHINE_IDS[i] for i in orphan_slots]}  "
                f"-> penalty={orphan_penalty:+.4f}")

        # ─────────────────────────────────────────────────────────────────────
        # C. WAGES  (monthly OPEX)
        # ─────────────────────────────────────────────────────────────────────
        self._log.info("")
        self._log.info("-- C. WAGES --------------------------------------------------")
        wages = 0.0
        for i, (m, w) in enumerate(self.slots):
            if w == 0:
                continue
            cost   = self.COST_STAFF[w]
            wages += cost
            dept   = self.DEPT_NAMES[self.SLOT_DEPT_MAP[i]]
            self._log.info(
                f"   Slot {i} ({self.MACHINE_IDS[i]}/{dept}): "
                f"{w_names[w]} -- EUR {cost:,}/month")
        self.budget -= wages
        self._log.info(f"   Total wages : EUR {wages:,.2f}")
        self._log.info(f"   Budget after wages: EUR {self.budget:>12,.2f}")

        # ─────────────────────────────────────────────────────────────────────
        # D. PRODUCTION
        # ─────────────────────────────────────────────────────────────────────
        self._log.info("")
        self._log.info("-- D. PRODUCTION ---------------------------------------------")
        self._log.info(f"   Orders in queue: {len(self.accepted_orders)}")

        total_opex = 0.0
        revenue    = 0.0
        penalty    = 0.0

        # Compute total available capacity per dept ONCE at the start of the
        # production loop. Each order draws from this shared pool.
        # Previously compute_capacity() was called fresh per order, giving
        # every order the full dept capacity regardless of prior consumption.
        remaining_capacity = {
            d: self.compute_capacity(d)
            for d in range(len(self.DEPT_NAMES))
        }

        self._log.info("   Department capacities this month:")
        for d_idx, d_name in enumerate(self.DEPT_NAMES):
            cap = remaining_capacity[d_idx]
            self._log.info(f"     {d_name:<12}: {cap:>12,.1f} s = {cap/3600:.2f} h")

        for o in list(self.accepted_orders):
            self._log.info(
                f"   Processing order {o['id']} "
                f"(product={o['product_id']}, priority={o['priority']}, "
                f"deadline={o['deadline']}d):")

            for d_name, req in list(o['dept_requirements'].items()):
                if req <= 0:
                    self._dbg.debug(f"     {d_name}: already complete")
                    continue
                if d_name not in self.DEPT_NAMES:
                    continue

                d   = self.DEPT_NAMES.index(d_name)
                cap = remaining_capacity[d]

                self._log.info(f"     Dept {d_name}:")
                self._log.info(f"       Remaining : {req:>10,.1f} s")
                self._log.info(f"       Capacity  : {cap:>10,.1f} s")

                if cap <= 0:
                    self._log.info(f"       -> BLOCKED (no capacity)")
                    continue

                # Scrap-adjusted input requirement
                scrap = max(
                    [self.M_SCRAP[self.slots[i][0]]
                     for i in range(self.NUM_SLOTS)
                     if self.SLOT_DEPT_MAP[i] == d and self.slots[i][0] > 0],
                    default=0.0
                )
                req_adj = req / (1.0 - scrap) if scrap < 1.0 else req
                work    = min(req_adj, cap)
                good    = work * (1.0 - scrap)

                o['dept_requirements'][d_name] -= good

                # Deduct consumed capacity from the shared pool
                remaining_capacity[d] -= work

                self._dbg.debug(
                    f"       Scrap={scrap*100:.2f}%  "
                    f"req_adj={req_adj:,.1f}  work={work:,.1f}  good={good:,.1f}")

                # Machine OPEX: Betriebskosten/h x (work_seconds / 3600)
                active_opex = [
                    self.M_HOURLY_OPEX[d][self.slots[i][0]]
                    for i in range(self.NUM_SLOTS)
                    if self.SLOT_DEPT_MAP[i] == d and self.slots[i][0] > 0
                ]
                avg_opex   = float(np.mean(active_opex)) if active_opex else 0.0
                dept_cost  = avg_opex * (work / 3600.0)
                total_opex += dept_cost

                self._log.info(
                    f"       Good output : {good:>10,.1f} s  (scrap={scrap*100:.2f}%)")
                self._log.info(
                    f"       OPEX        : EUR {dept_cost:.4f}  "
                    f"= EUR {avg_opex:.2f}/h x {work/3600:.4f}h")
                self._log.info(
                    f"       Remaining   : {o['dept_requirements'][d_name]:>10,.1f} s")

            # Deadline countdown (30 days per month)
            o['deadline'] -= 30
            self._log.info(f"     Deadline after -30d: {o['deadline']}d")

            # Late penalty: 15% of sales price per complete overdue week
            if o['deadline'] < 0:
                weeks     = math.ceil(abs(o['deadline']) / 7)
                order_pen = o['sales_price'] * self.PENALTY_RATE_WEEKLY * weeks
                penalty  += order_pen
                self._log.info(
                    f"     ORDER LATE {abs(o['deadline'])}d = {weeks} week(s)")
                self._log.info(
                    f"       Penalty = EUR {o['sales_price']:,.2f} x "
                    f"{self.PENALTY_RATE_WEEKLY*100:.0f}% x {weeks} = "
                    f"EUR {order_pen:,.2f}")
            else:
                self._log.info(f"     Order on time ({o['deadline']}d remaining)")

            # Order completion check
            remaining = sum(o['dept_requirements'].values())
            if remaining <= 0:
                revenue += o['sales_price']
                self.accepted_orders.remove(o)
                self._log.info(
                    f"     ORDER COMPLETE -- revenue: EUR {o['sales_price']:,.2f}")
            else:
                self._log.info(
                    f"     Still in progress -- {remaining:,.1f} s remaining")

        self.budget += revenue
        self.budget -= (total_opex + penalty)

        self._log.info("")
        self._log.info("-- D. PRODUCTION SUMMARY -------------------------------------")
        self._log.info(f"   Revenue this month  : EUR {revenue:>12,.2f}")
        self._log.info(f"   Machine OPEX        : EUR {total_opex:>12,.4f}")
        self._log.info(f"   Late penalties      : EUR {penalty:>12,.2f}")
        self._log.info(f"   Budget after prod.  : EUR {self.budget:>12,.2f}")

        # ─────────────────────────────────────────────────────────────────────
        # E. REWARD
        # ─────────────────────────────────────────────────────────────────────
        # Base: R = (Revenue - Wages - OPEX - Penalties) / 500,000
        # Shaping S1: +0.1 * min(budget_ratio, 1.0) -- capped so S1 stays
        #             bounded even when budget grows well above starting value
        # Shaping S2: -0.5 x max(0, 0.20 - r) / 0.20 -- steep penalty < 20% budget
        # Shaping S3: orphan_penalty -- penalises machine slots with no staff
        net_profit  = revenue - wages - total_opex - penalty
        reward_base = net_profit / 500_000.0

        budget_ratio = self.budget / self.INITIAL_BUDGET
        s1 = 0.1 * min(budget_ratio, 1.0)
        s2 = (-0.5 * (0.20 - budget_ratio) / 0.20
              if budget_ratio < 0.20 else 0.0)
        reward = reward_base + s1 + s2 - orphan_penalty

        self._log.info("")
        self._log.info("-- E. REWARD -------------------------------------------------")
        self._log.info(
            f"   R_base = (EUR {revenue:,.2f} - EUR {wages:,.2f} - "
            f"EUR {total_opex:,.4f} - EUR {penalty:,.2f}) / 500,000")
        self._log.info(f"   R_base = {reward_base:.6f}")
        self._log.info(
            f"   S1 (budget health) = {s1:+.4f}  "
            f"(ratio={budget_ratio:.3f}, capped at 1.0)")
        self._log.info(f"   S2 (low-budget)    = {s2:+.4f}")
        self._log.info(f"   S3 (orphan slots)  = {-orphan_penalty:+.4f}")
        self._log.info(f"   Total reward       = {reward:.6f}")

        # ─────────────────────────────────────────────────────────────────────
        # F. ADVANCE TIME & GENERATE NEW ORDERS
        # ─────────────────────────────────────────────────────────────────────
        self.month += 1

        # [GL] 2-3 new orders per interval
        self.current_orders = self.generator.generate_orders(
            2025, random.randint(2, 3), is_start=False
        )

        terminated = self.budget < 0
        truncated  = self.month > self.TIME_HORIZON

        self._log.info("")
        self._log.info("-- F. END OF MONTH -------------------------------------------")
        self._log.info(f"   Next month        : {self.month}")
        self._log.info(f"   Final budget      : EUR {self.budget:>12,.2f}")
        self._log.info(f"   Backlog orders    : {len(self.accepted_orders)}")
        self._log.info(f"   New orders next   : {len(self.current_orders)}  "
                       f"[constraint: 2 <= N <= 3]")
        for o in self.current_orders:
            self._log.info(f"     {o['id']} | {o['product_id']} | "
                           f"qty={o['quantity']} | "
                           f"EUR {o['sales_price']:,.2f} | "
                           f"deadline={o['deadline']}d")
        if terminated:
            self._log.info("   *** EPISODE TERMINATED -- BANKRUPTCY ***")
        elif truncated:
            self._log.info("   *** EPISODE TRUNCATED -- TIME HORIZON REACHED ***")

        info = {
            "json_payload": self.generate_json_payload(
                self.month - 1, accepted_now, prev_slots=prev_slots
            )
        }

        return self._get_obs(), reward, terminated, truncated, info

    # =========================================================================
    # ACTION MASKING
    # =========================================================================
    def valid_action_mask(self):
        """
        Return flat boolean mask of shape (sum(action_space.nvec),) where
        True = valid, False = forbidden.

        Called every step by sb3-contrib ActionMasker wrapper.

        Constraints enforced:
          [C1a] No order in that slot -> accept=1 forbidden
          [C2]  Non-reconfiguration month -> all machine/staff changes blocked
          [C3]  Budget constraint -> machine tier blocked if purchase cost +
                current monthly wages would push budget below 0.
                Cumulative CAPEX is tracked across slots to prevent multiple
                purchases in one step from collectively exceeding the budget.
          [C4]  Profi + Azubi forbidden on the same slot (min staff constraint)
          [C5]  Empty machine slot -> no staff allowed
        """
        nvec   = self.action_space.nvec
        mask   = np.ones(sum(nvec), dtype=bool)
        starts = np.concatenate([[0], np.cumsum(nvec[:-1])])

        # ── [C1a] Empty order slots ───────────────────────────────────────────
        # If no real order exists in a slot, accept=1 is forbidden.
        n_real = len(self.current_orders)
        for i in range(self.MAX_ORDERS):
            acc_idx  = 2 * i
            prio_idx = 2 * i + 1
            if i >= n_real:
                mask[starts[acc_idx] + 1] = False
                ps = starts[prio_idx]
                mask[ps: ps + nvec[prio_idx]] = False
                mask[ps] = True

        # ── [C2] Temporal constraint ──────────────────────────────────────────
        # Reconfiguration allowed at Month 1 and Months 3, 6, 9 only.
        # Month 12 excluded: final step, no production benefit from purchase.
        is_reconfig = (self.month == 1 or
                       (self.month % 3 == 0 and self.month < self.TIME_HORIZON))

        if not is_reconfig:
            for i in range(self.NUM_SLOTS):
                mach_idx  = 2 * self.MAX_ORDERS + 2 * i
                staff_idx = 2 * self.MAX_ORDERS + 2 * i + 1
                current_m = int(self.slots[i][0])
                current_s = int(self.slots[i][1])

                ms = starts[mach_idx]
                mask[ms: ms + nvec[mach_idx]] = False
                mask[ms + current_m] = True

                ss = starts[staff_idx]
                mask[ss: ss + nvec[staff_idx]] = False
                mask[ss + current_s] = True

        else:
            # ── [C3] Budget constraint (with wage buffer + cumulative CAPEX) ──
            # Compute current monthly wages once before the slot loop.
            # This is the wage bill based on current staff BEFORE any changes
            # this step -- a conservative safe buffer.
            monthly_wages = sum(
                self.COST_STAFF[int(self.slots[j][1])]
                for j in range(self.NUM_SLOTS)
                if int(self.slots[j][1]) > 0
            )

            # simulated_budget tracks how much budget remains after each
            # approved purchase within this mask evaluation pass.
            # This prevents multiple individually-affordable purchases from
            # cumulatively exceeding the available budget.
            simulated_budget = self.budget

            for i in range(self.NUM_SLOTS):
                mach_idx  = 2 * self.MAX_ORDERS + 2 * i
                staff_idx = 2 * self.MAX_ORDERS + 2 * i + 1
                current_m = int(self.slots[i][0])
                ms = starts[mach_idx]
                ss = starts[staff_idx]

                for tier in range(4):
                    if tier == current_m:
                        continue   # keeping current machine costs nothing
                    cost = self.COST_MACHINE[tier]
                    # Block if purchase + wages would leave budget < 0.
                    # Uses simulated_budget so previous purchases in this
                    # same mask pass are already accounted for.
                    if simulated_budget - cost - monthly_wages < 0:
                        mask[ms + tier] = False
                    else:
                        # Tentatively reserve this budget for the simulation
                        # (takes the most expensive still-affordable tier as
                        # the worst-case reservation per slot).
                        pass

                # Update simulated_budget with the cheapest new-machine cost
                # that is still allowed, to give subsequent slots a realistic
                # remaining-budget estimate.
                # Find the lowest-cost new purchase allowed for this slot.
                allowed_costs = [
                    self.COST_MACHINE[t]
                    for t in range(4)
                    if t != current_m and mask[ms + t]
                ]
                if allowed_costs:
                    simulated_budget -= min(allowed_costs)

                # ── [C4] Profi + Azubi forbidden ──────────────────────────────
                # Only block Azubi on this specific slot if the slot currently
                # holds a Profi machine. This is the correct, minimal constraint.
                # (The previous version also blocked Azubi globally whenever Profi
                # was affordable, which incorrectly restricted Basic/Advanced slots.)
                if current_m == 3 and nvec[staff_idx] > 1:
                    mask[ss + 1] = False   # Azubi forbidden on active Profi slot

                # ── [C5] Empty slot -> no staff ───────────────────────────────
                if current_m == 0:
                    for s in range(1, nvec[staff_idx]):
                        mask[ss + s] = False

        # Safety: ensure every sub-action has at least one valid value
        for j, n in enumerate(nvec):
            sub = mask[starts[j]: starts[j] + n]
            if not sub.any():
                mask[starts[j]] = True

        return mask

    # =========================================================================
    # OBSERVATION
    # =========================================================================
    def _get_obs(self):
        """
        Build and return the 28-element observation vector.

        Layout:
          [0]       t / T                         (normalised month)
          [1]       B_t / B_0                     (normalised budget)
          [2..17]   slots.flatten()               (8 slots x [machine, staff])
          [18..27]  order features (5 x [deadline/30, price/100000])
        Total: 1 + 1 + 16 + 10 = 28
        """
        obs = [
            self.month / self.TIME_HORIZON,
            self.budget / self.INITIAL_BUDGET
        ]
        obs.extend(self.slots.flatten().tolist())
        for i in range(self.MAX_ORDERS):
            if i < len(self.current_orders):
                o = self.current_orders[i]
                obs.append(o['deadline']    / 30.0)
                obs.append(o['sales_price'] / 100_000.0)
            else:
                obs.extend([0.0, 0.0])
        return np.array(obs, dtype=np.float32)

    # =========================================================================
    # JSON PAYLOAD  (for serious-game frontend)
    # =========================================================================
    def generate_json_payload(self, current_month, accepted_orders,
                              prev_slots=None):
        """
        Build the structured JSON message for the serious-game UI.

        Output format matches the RegularEvent specification:
          - information: timestamp first, messageType = RegularEvent,
                         target = Simulation
          - acceptedOrders: camelCase key, orderID (uppercase), priority as int
          - machineSlots: ALL 8 slots always included.
                          Empty slots use null for machine/worker fields.
                          Spelling: Schweissen (no sharp-s character)

        Parameters
        ----------
        current_month   : int              -- month number for messageId
        accepted_orders : list             -- orders accepted this step
        prev_slots      : np.ndarray|None  -- unused, kept for API compatibility
        """
        machine_types = {0: None, 1: "Basic", 2: "Advanced", 3: "Pro"}
        worker_types  = {0: None, 1: "Azubi", 2: "Geselle",
                         3: "Meister", 4: "Leiharbeiter"}
        worker_names  = {
            0: None,
            1: "Mia Reimers",
            2: "Marco Albrecht",
            3: "Karl-Heinz Brommer",
            4: "Leiharbeiter"
        }

        # Department names -- ASCII spelling, no German special characters
        # Two slots per dept: slot index within dept -> slotNr 1 or 2
        dept_process_names = [
            "Laserschneiden",   # dept 0 -- slots 0, 1
            "Biegen",           # dept 1 -- slots 2, 3
            "Rohrbiegen",       # dept 2 -- slots 4, 5
            "Schweissen",       # dept 3 -- slots 6, 7  (no sharp-s)
        ]

        # ── Accepted orders ───────────────────────────────────────────────────
        # orderID uppercase, priority as integer (not string)
        acc_list = [
            {"orderID":  str(o.get("id", "NA")),
             "priority": int(o.get("priority", 1))}
            for o in accepted_orders
        ]

        # ── Machine slots -- ALL 8 slots, null for empty ──────────────────────
        # Empty slots (machine=0) use null for all assigned fields.
        # This matches the RegularEvent spec which always sends all 8 slots.
        slots_payload = []
        for i in range(self.NUM_SLOTS):
            m, w      = int(self.slots[i][0]), int(self.slots[i][1])
            dept      = self.SLOT_DEPT_MAP[i]
            slot_nr   = (i % 2) + 1          # 0->1, 1->2, 2->1, 3->2, ...
            proc_type = dept_process_names[dept]

            if m == 0:
                # Empty slot -- all assigned fields are null
                slots_payload.append({
                    "processType":         proc_type,
                    "slotNr":              slot_nr,
                    "assignedMachineType": None,
                    "assignedWorkerType":  None,
                    "assignedWorker":      None
                })
            else:
                slots_payload.append({
                    "processType":         proc_type,
                    "slotNr":              slot_nr,
                    "assignedMachineType": machine_types[m],
                    "assignedWorkerType":  worker_types[w],
                    "assignedWorker":      worker_names.get(w, None)
                })

        return {
            "information": {
                "timestamp":   datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "messageId":   str(current_month),
                "source":      "AI-agent",
                "target":      "Simulation",
                "messageType": "RegularEvent"
            },
            "payload": {
                "acceptedOrders": acc_list,
                "machineSlots":   slots_payload
            }
        }
