import pandas as pd
import numpy as np
import random
import re
import logging

# =============================================================================
# OrderGenerator — ManExMa Level 1
# =============================================================================
# Generates customer orders from three CSV datasets:
#   - Produktliste   : product catalogue (quantity bounds, price, deadline)
#   - Kundenliste    : customer directory
#   - Produktstruktur: Bill-of-Materials + routing steps + process parameters
#
# LEVEL 1 CHANGES vs previous version:
#   1. Material cost removed entirely — no budget deduction on order acceptance.
#      Sales price is derived from the BOM base price × margin (same formula
#      as before) but is now purely the revenue received on completion.
#   2. penalty_risk field removed — it was stored but never used anywhere.
#      The late penalty rate (15%/week) is a fixed constant in environment.py.
#   3. No random events — events belong to Level 2 only (see environment.py).
#
# Every order carries:
#   id, customer_id, product_id, quantity, sales_price,
#   dept_requirements (seconds per dept), deadline, priority
# =============================================================================


class OrderGenerator:

    def __init__(self, product_file, customer_file, structure_file):
        """
        Load the three Level-1 CSV datasets.
        ASSUMPTION: Files are comma-separated (.csv) exports of the Excel sheets
        with headers matching the original column names exactly after stripping
        leading/trailing whitespace.
        """
        try:
            self.products_df  = pd.read_csv(product_file)
            self.customers_df = pd.read_csv(customer_file)
            self.structure_df = pd.read_csv(structure_file)

            self.products_df.columns  = self.products_df.columns.str.strip()
            self.customers_df.columns = self.customers_df.columns.str.strip()
            self.structure_df.columns = self.structure_df.columns.str.strip()

            # Set first column as index for .loc["row", "col"] lookups
            self.structure_df.set_index(self.structure_df.columns[0], inplace=True)

        except Exception as e:
            print(f"CRITICAL ERROR loading CSV files: {e}")
            self.products_df  = pd.DataFrame()
            self.customers_df = pd.DataFrame()
            self.structure_df = pd.DataFrame()

        # -----------------------------------------------------------------------
        # LASER CUTTING SPEED TABLE  [Source: Maschinentabelle_Laserschneiden]
        # -----------------------------------------------------------------------
        # Cutting speed [m/min] indexed by material thickness [mm] and tier.
        # Basic and Advanced share most values but diverge at certain thicknesses.
        # Profi covers the widest range including stock >= 10 mm.
        # -----------------------------------------------------------------------
        self.laser_speed_table = {
            # tier 1 = Basic  (TruLaser mit TruDisk 3001)
            1: {
                1:9.0, 1.3:7.2, 1.5:6.4, 2:5.5, 2.5:4.7,
                3:4.3, 3.5:3.9, 4:3.7,   4.5:3.3, 5:3.2,
                6:2.8, 8:2.15
                # Basic cannot cut thickness >= 10 mm (no table entry)
            },
            # tier 2 = Advanced  (TruLaser mit TruDisk 8001)
            2: {
                1:9.0, 1.3:7.2, 1.5:6.4, 2:5.5, 2.5:4.9,
                3:4.3, 3.5:3.9, 4:3.7,   4.5:3.5, 5:3.3,
                6:3.0, 8:2.6
                # Advanced cannot cut thickness >= 10 mm (no table entry)
            },
            # tier 3 = Profi  (TruLaser mit TruDisk 12001)
            3: {
                1:9.0, 1.3:7.2, 1.5:6.4, 2:5.5,  2.5:4.9,
                3:4.3, 3.5:3.9, 4:3.7,   4.5:3.5, 5:3.3,
                6:3.0, 8:2.6, 10:3.0, 12:2.9, 12.7:2.8,
                14:2.8, 15:2.7, 16:2.4, 18:2.1, 19:2.0,
                20:2.0, 22:1.5, 25:1.2, 30:0.8
            }
        }

        # -----------------------------------------------------------------------
        # LASER SETUP TIMES PER TIER  [Source: Maschinentabelle_Laserschneiden]
        # -----------------------------------------------------------------------
        # Sum of all pro-Auftrag setup steps:
        #   Neue Rohtafel + Programm laden + Entladen + Restgitter + Spänebehälter
        #   Basic/Advanced = 240+600+15+180+360 = 1395 s
        #   Profi          =  60+  0+15+180+360 =  615 s
        # Pallet exchange (60 in + 60 out) = 120 s pro Charge, all tiers.
        # -----------------------------------------------------------------------
        self.laser_setup_s  = {1: 1395, 2: 1395, 3: 615}
        self.laser_pallet_s = 120   # [s] per piece (pro Charge), all tiers

        # -----------------------------------------------------------------------
        # BIEGEN SETUP TIMES PER TIER  [Source: Maschinentabelle_Biegen]
        # -----------------------------------------------------------------------
        # Maschine kalibrieren + Neue Werkzeuge:
        #   Basic/Advanced = 240+600 = 840 s
        #   Profi          =  60+  0 =  60 s
        # -----------------------------------------------------------------------
        self.biegen_setup_s = {1: 840, 2: 840, 3: 60}

        # -----------------------------------------------------------------------
        # ROHRBIEGEN SETUP & PROCESS TIMES  [Source: Maschinentabelle_Rohrbiegen]
        # -----------------------------------------------------------------------
        #   Step              Basic  Advanced  Profi   Unit
        #   Daten eintragen    60     60        60     s  pro Auftrag (setup)
        #   Rohr schneiden    105    105        45     s  pro Stück
        #   Biegen            120     60        60     s  pro Stück per bend
        # -----------------------------------------------------------------------
        self.rohr_setup_s = {1: 60,  2: 60,  3: 60 }   # pro Auftrag
        self.rohr_cut_s   = {1: 105, 2: 105, 3: 45 }   # pro Stück
        self.rohr_bend_s  = {1: 120, 2: 60,  3: 60 }   # pro Stück per bend

        # -----------------------------------------------------------------------
        # SCHWEISSEN SETUP & PROCESS TIMES  [Source: Maschinentabelle_Schweissen]
        # -----------------------------------------------------------------------
        #   Step       Basic   Advanced   Profi   Unit
        #   Rüsten      900     1800       7200   s  pro Auftrag
        #   Schweissen  360      180         90   s  pro Stück
        # -----------------------------------------------------------------------
        self.schweiss_setup_s   = {1: 900,  2: 1800, 3: 7200}
        self.schweiss_process_s = {1: 360,  2: 180,  3: 90  }

        # Logger — child of "manexma" hierarchy so configure_logging() covers it
        self._log = logging.getLogger("manexma.orders")

        # Order count bounds  [GL – Global Parameters]
        # Starting phase: 2 <= N <= 4
        # Each interval : 2 <= N <= 3
        self.MIN_ORDERS_START    = 2
        self.MAX_ORDERS_START    = 4
        self.MIN_ORDERS_INTERVAL = 2
        self.MAX_ORDERS_INTERVAL = 3

        # Monotonically increasing counter for unique order IDs
        self.order_counter = 1

    # -----------------------------------------------------------------------
    # UTILITY: SAFE FLOAT PARSER
    # -----------------------------------------------------------------------
    def _safe_float(self, val):
        """
        Convert European-format currency/percentage strings to Python floats.
        Examples: '200,00 EUR' -> 200.0  |  '80%' -> 80.0  |  NaN -> 0.0
        """
        if pd.isna(val) or val == '':
            return 0.0
        val = str(val).replace('EUR', '').replace('€', '').replace('%', '').replace(' ', '')
        val = val.replace(',', '.')   # German decimal comma -> dot
        try:
            return float(re.sub(r'[^\d.]', '', val))
        except Exception:
            return 0.0

    # -----------------------------------------------------------------------
    # UTILITY: LASER SPEED LOOKUP (tier-aware)
    # -----------------------------------------------------------------------
    def _get_laser_speed(self, thickness, tier=1):
        """
        Return cutting speed [m/min] for a given thickness [mm] and tier.
        Falls back to the nearest listed thickness if exact value is absent.
        Returns 0.0 when the tier cannot cut that thickness at all.
        """
        table = self.laser_speed_table.get(tier, self.laser_speed_table[1])
        if not table:
            return 0.0
        if thickness in table:
            return table[thickness]
        closest = min(table.keys(), key=lambda x: abs(x - thickness))
        return table[closest]

    # -----------------------------------------------------------------------
    # CORE: CALCULATE DEPT PROCESSING TIMES
    # -----------------------------------------------------------------------
    def calculate_dept_requirements(self, product_id, quantity, machine_tiers=None):
        """
        Calculate required processing time [seconds] per department.

        LEVEL 1 CHANGE: Material cost calculation removed entirely.
        Only dept_requirements (seconds) are returned — no cost figure.

        Parameters
        ----------
        product_id    : str  – e.g. "A1"
        quantity      : int  – number of finished units ordered
        machine_tiers : dict – optional dept->tier mapping for tier-specific times.
                               Defaults to tier 1 (Basic) for all departments.

        Returns
        -------
        dept_seconds : dict
            Keys: "Laser", "Biegen", "Rohr", "Schweissen"  (ASCII, no special chars)
            Values: total seconds required in that department
        """
        if machine_tiers is None:
            machine_tiers = {"Laser": 1, "Biegen": 1, "Rohr": 1, "Schweissen": 1}

        clean_id = str(product_id).strip()
        cols = [c for c in self.structure_df.columns
                if str(c).startswith(f"{clean_id}-")]

        # CONSTRAINT: keys must exactly match DEPT_NAMES in environment.py
        dept_seconds = {
            "Laser":      0.0,
            "Biegen":     0.0,
            "Rohr":       0.0,
            "Schweissen": 0.0   # ASCII spelling — matches environment.py
        }

        for col in cols:
            # CONSTRAINT [PS – Demand Mapping]:
            #   Q(component) = Q(product) x BOM coefficient (Anzahl pro Produkt)
            count    = self._safe_float(self.structure_df.loc["Anzahl pro Produkt", col])
            comp_qty = quantity * count

            # CONSTRAINT [PS – Sequential Steps]: Schritt 1 -> Schritt 4
            for step in ["Schritt 1", "Schritt 2", "Schritt 3", "Schritt 4"]:
                if step not in self.structure_df.index:
                    continue

                step_name = str(self.structure_df.loc[step, col]).strip()
                if step_name in ("nan", ""):
                    continue

                # ── LASERSCHNEIDEN ────────────────────────────────────────
                if "Laserschneiden" in step_name:
                    tier      = machine_tiers.get("Laser", 1)
                    thickness = self._safe_float(
                        self.structure_df.loc["Dicke [mm]", col])
                    length_mm = self._safe_float(
                        self.structure_df.loc["Konturlänge [mm]", col])

                    speed_m_per_min = self._get_laser_speed(thickness, tier)

                    if speed_m_per_min > 0:
                        # CONSTRAINT [ML]: T_cut = (L_mm/1000) / (v_m_per_min/60) [s]
                        cut_time_s = (length_mm / 1000.0) / (speed_m_per_min / 60.0)
                    else:
                        # Tier cannot cut this thickness — infinite time signals
                        # to the agent that a machine upgrade is needed
                        cut_time_s = float('inf')

                    setup  = self.laser_setup_s[tier]
                    pallet = self.laser_pallet_s   # pro Charge (per piece)
                    dept_seconds["Laser"] += setup + (pallet + cut_time_s) * comp_qty

                # ── ROHRBIEGEN ────────────────────────────────────────────
                elif "Rohrbiegen" in step_name:
                    tier  = machine_tiers.get("Rohr", 1)
                    bends = self._safe_float(
                        self.structure_df.loc["Anzahl RB", col])

                    # CONSTRAINT [MR]: setup + (cut + bend x bends) x comp_qty
                    setup          = self.rohr_setup_s[tier]
                    time_per_piece = (self.rohr_cut_s[tier] +
                                      self.rohr_bend_s[tier] * max(1, bends))
                    dept_seconds["Rohr"] += setup + time_per_piece * comp_qty

                # ── BIEGEN ────────────────────────────────────────────────
                elif "Biegen" in step_name:
                    tier  = machine_tiers.get("Biegen", 1)
                    bends = self._safe_float(
                        self.structure_df.loc["Anzahl GB", col])

                    # CONSTRAINT [MB]: setup + (60 x bends + Messen) x comp_qty
                    # Messen = 30 s for Basic/Advanced, 0 s for Profi
                    setup          = self.biegen_setup_s[tier]
                    messen         = 30.0 if tier < 3 else 0.0
                    time_per_piece = (bends * 60.0) + messen
                    dept_seconds["Biegen"] += setup + time_per_piece * comp_qty

                # ── SCHWEISSEN ────────────────────────────────────────────
                elif "Schweissen" in step_name:
                    tier = machine_tiers.get("Schweissen", 1)

                    # CONSTRAINT [MS]: setup + process x comp_qty
                    setup          = self.schweiss_setup_s[tier]
                    time_per_piece = self.schweiss_process_s[tier]
                    dept_seconds["Schweissen"] += setup + time_per_piece * comp_qty

        return dept_seconds

    # -----------------------------------------------------------------------
    # SALES PRICE HELPER
    # -----------------------------------------------------------------------
    def _compute_sales_price(self, pid, qty, prod_row):
        """
        Derive the sales price for an order.

        LEVEL 1: No material cost.  Revenue = sales price received on completion.

        Priority of price source:
          1. 'Verkaufspreis' column in Produktliste (direct unit price x qty)
          2. BOM base price (sum of Preis/Stuck x Anzahl) x (1 + Marge) x qty
          3. Absolute fallback: EUR 100/unit x qty
        """
        # Option 1: direct unit sales price from CSV
        if 'Verkaufspreis' in prod_row.index:
            unit_price = self._safe_float(prod_row['Verkaufspreis'])
            if unit_price > 0:
                return unit_price * qty, "Verkaufspreis column"

        # Option 2: BOM base price x margin
        margin_pct = self._safe_float(prod_row.get('Marge', 0))
        if margin_pct <= 0:
            margin_pct = 0.80
        if margin_pct > 1.0:
            margin_pct = margin_pct / 100.0

        clean_id = str(pid).strip()
        cols = [c for c in self.structure_df.columns
                if str(c).startswith(f"{clean_id}-")]

        base_per_unit = 0.0
        for col in cols:
            count = self._safe_float(self.structure_df.loc["Anzahl pro Produkt", col])
            price = self._safe_float(self.structure_df.loc["Preis/Stück", col])
            base_per_unit += price * count

        if base_per_unit > 0:
            return base_per_unit * (1.0 + margin_pct) * qty, \
                   f"BOM base {base_per_unit:.2f} x (1+{margin_pct:.2f}) x {qty}"

        # Option 3: absolute fallback
        return 100.0 * qty, "fallback EUR 100/unit"

    # -----------------------------------------------------------------------
    # ORDER GENERATION
    # -----------------------------------------------------------------------
    def generate_orders(self, current_year, num_orders=3, is_start=False):
        """
        Generate num_orders customer orders from the product catalogue.

        CONSTRAINT [GL – Order Availability]:
          Starting phase : 2 <= N <= 4  (is_start=True)
          Each interval  : 2 <= N <= 3  (is_start=False)
          num_orders is clamped to the correct bounds internally.

        CONSTRAINT [PL – Batch-aligned Quantity]:
          Q = min_q + k x batch,  k in {0, 1, ..., floor((max_q - min_q) / batch)}

        CONSTRAINT [PL – Delivery Window]:
          14 days <= deadline <= 28 days

        Parameters
        ----------
        current_year : int  – year prefix for order IDs (e.g. 2025 -> "2025-0001")
        num_orders   : int  – requested count; clamped to bounds
        is_start     : bool – True when called from reset() (starting phase)
        """
        if is_start:
            lo, hi = self.MIN_ORDERS_START, self.MAX_ORDERS_START
        else:
            lo, hi = self.MIN_ORDERS_INTERVAL, self.MAX_ORDERS_INTERVAL

        num_orders = max(lo, min(hi, num_orders))

        phase_label = "STARTING PHASE" if is_start else "MONTHLY INTERVAL"
        self._log.info("")
        self._log.info("── ORDER GENERATION ───────────────────────────────────────────")
        self._log.info(f"   Phase             : {phase_label}")
        self._log.info(f"   Orders to generate: {num_orders}  "
                       f"[constraint: {lo} <= N <= {hi}]")

        if self.products_df.empty:
            raise RuntimeError(
                "OrderGenerator: product DataFrame is empty — cannot generate orders. "
                "Check that the CSV files were loaded correctly."
            )

        orders = []

        for order_num in range(num_orders):
            order_id = f"{current_year}-{self.order_counter:04d}"
            self._log.info("")
            self._log.info(f"   +-- Generating order {order_num + 1}/{num_orders}"
                           f"  ID: {order_id}")

            # ── Product selection ──────────────────────────────────────────
            prod      = self.products_df.sample(n=1).iloc[0]
            pid       = str(prod['Produkt-ID']).strip()
            prod_name = str(prod.get('Bezeichnung', pid)).strip()
            self._log.info(f"   |   Product  : {pid} - {prod_name}")

            # ── Customer selection ─────────────────────────────────────────
            try:
                customer  = self.customers_df.sample(n=1).iloc[0]
                cust_id   = str(customer['Kundennummer']).strip()
                cust_name = str(customer.get('Kunde', cust_id)).strip()
            except Exception:
                cust_id   = "K-0000"
                cust_name = "Unknown"
            self._log.info(f"   |   Customer : {cust_id} - {cust_name}")

            # ── Batch-aligned quantity ─────────────────────────────────────
            # CONSTRAINT [PL]: Q = min_q + k x batch
            min_q = int(self._safe_float(prod['Stückzahl Min']))
            max_q = int(self._safe_float(prod['Stückzahl Max']))
            batch = int(self._safe_float(prod['Chargengröße']))

            if batch > 0 and max_q > min_q:
                steps = int((max_q - min_q) / batch)
                k     = random.randint(0, steps)
                qty   = min_q + k * batch
                self._log.info(
                    f"   |   Quantity : {qty}  "
                    f"= {min_q} + {k}x{batch}  [range {min_q}-{max_q}]")
            else:
                qty = max(1, min_q)
                self._log.info(f"   |   Quantity : {qty}  (fallback: max(1, min_q))")

            # ── Dept processing times ──────────────────────────────────────
            depts        = self.calculate_dept_requirements(pid, qty)
            total_work_s = sum(depts.values())

            self._log.info(f"   |   Dept. requirements (tier-1 baseline):")
            for dept, secs in depts.items():
                self._log.info(
                    f"   |     {dept:<12}: {secs:>10,.1f} s = {secs/3600:.2f} h")
            self._log.info(
                f"   |     {'TOTAL':<12}: {total_work_s:>10,.1f} s = "
                f"{total_work_s/3600:.2f} h")

            # ── Sales price ────────────────────────────────────────────────
            # LEVEL 1: No material cost mechanism.
            # Revenue is the full sales price, received only on order completion.
            sales_price, price_source = self._compute_sales_price(pid, qty, prod)
            self._log.info(
                f"   |   Sales price: EUR {sales_price:>10,.2f}  [{price_source}]")
            self._log.info(
                f"   |   NOTE: No material cost deducted (Level 1 rule)")

            # ── Delivery deadline ──────────────────────────────────────────
            # CONSTRAINT [PL]: 14 <= deadline <= 28 days
            try:
                min_del  = int(self._safe_float(prod['Lieferfrist Min (Tage)']))
                max_del  = int(self._safe_float(prod['Lieferfrist Max (Tage)']))
                deadline = random.randint(min_del, max_del)
                self._log.info(
                    f"   |   Deadline   : {deadline} days  "
                    f"[constraint: {min_del}-{max_del} days]")
            except Exception:
                deadline = random.randint(14, 28)
                self._log.info(
                    f"   |   Deadline   : {deadline} days  (fallback 14-28)")

            order = {
                "id":                order_id,
                "customer_id":       cust_id,
                "product_id":        pid,
                "quantity":          int(qty),
                "sales_price":       float(sales_price),
                "dept_requirements": depts,     # seconds per dept, ASCII keys
                "deadline":          deadline,
                "priority":          1           # default; overwritten by agent action
            }
            orders.append(order)
            self._log.info(
                f"   +-- Order {order_id} finalised  "
                f"price=EUR {sales_price:,.2f}  deadline={deadline}d")
            self.order_counter += 1

        self._log.info("")
        self._log.info(
            f"   {len(orders)} order(s) generated and ready for agent decision.")
        self._log.info("───────────────────────────────────────────────────────────────")
        return orders