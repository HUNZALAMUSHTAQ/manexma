import os
import json
import logging
from sb3_contrib import MaskablePPO
from environment import ManExMaEnv, configure_logging


def run_inference():
    # ── Step 0: Wire up logging BEFORE creating the environment ──────────────
    # configure_logging() attaches handlers to the "manexma" logger hierarchy.
    # The environment and order generator use that hierarchy, so this single
    # call covers all log output automatically.
    #
    # level=logging.DEBUG  → every formula, intermediate value, constraint check
    # level=logging.INFO   → decisions and outcomes only (less verbose)
    configure_logging(
        log_file="manexma_inference.log",
        console=False,
        level=logging.DEBUG
    )

    print("==============================================")
    print("   ManExMa AI Agent - Detailed Evaluation     ")
    print("==============================================\n")

    # ── Step 1: Initialise the environment ───────────────────────────────────
    # ManExMaEnv is used directly — no wrapper needed for inference.
    # valid_action_mask() is called directly on env below.
    env = ManExMaEnv()

    # ── Step 2: Load the trained model ───────────────────────────────────────
    # env= passed so SB3 validates observation/action space consistency on load.
    model_path = "ppo_manexma_v8.zip"
    print(f"Loading trained model from: {model_path}.zip ...")
    try:
        model = MaskablePPO.load(model_path, env=env)
        print("Model loaded successfully!\n")
    except Exception as e:
        print(f"Error loading model: {e}")
        print(f"Make sure '{model_path}.zip' is in the same directory.")
        return

    # ── Step 3: Create output directory for JSON payloads ────────────────────
    output_dir = "json_outputs"
    os.makedirs(output_dir, exist_ok=True)
    print(f"JSON payloads will be saved to: ./{output_dir}/\n")

    # ── Step 4: Run the 12-month simulation ──────────────────────────────────
    obs, _ = env.reset()
    done = False

    # ── Diagnostic: print what the model decides on month 1 ──────────────────
    # This shows whether the model is actually accepting orders or not,
    # and whether the observation it receives looks correct.
    diag_mask   = env.valid_action_mask()
    diag_action, _ = model.predict(obs, action_masks=diag_mask, deterministic=True)
    print(f"[DIAG] Month 1 obs[:4]  : {obs[:4]}")
    print(f"[DIAG] Accept decisions : {diag_action[:10]}  (indices 0,2,4,6,8 = accept/reject per order)")
    print(f"[DIAG] Orders available : {len(env.current_orders)}")
    print()

    total_accepted  = 0
    total_completed = 0

    print(f"{'Month':<6} | {'Budget':>15} | {'Accepted':>8} | {'Completed':>9} | {'Queue':>5} | {'Reward':>8}")
    print("-" * 68)

    while not done:
        # Capture month BEFORE step() because step() increments self.month.
        current_month = env.month

        # Get action mask and predict.
        # deterministic=True -> greedy best action during evaluation,
        # no stochastic sampling noise (use False only during training).
        mask   = env.valid_action_mask()
        action, _states = model.predict(obs, action_masks=mask, deterministic=True)

        # Track queue size before step to derive completed order count.
        queue_before = len(env.accepted_orders)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        # ── Extract metrics ───────────────────────────────────────────────────
        # info only contains 'json_payload' (not 'accepted'/'completed').
        # Read accepted count from the payload; derive completions from queue delta.
        month_json  = info.get('json_payload', {})
        acc         = len(month_json.get('payload', {}).get('acceptedOrders', []))
        queue_after = len(env.accepted_orders)
        comp        = max(0, queue_before + acc - queue_after)

        total_accepted  += acc
        total_completed += comp

        # ── Save JSON payload ─────────────────────────────────────────────────
        # Use current_month (pre-step) so month_01_output.json always matches
        # the Month-1 decision, regardless of the internal counter after increment.
        if month_json:
            filename = os.path.join(output_dir, f"month_{current_month:02d}_output.json")
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(month_json, f, indent=4, ensure_ascii=False)

        print(
            f"{current_month:02d}     | "
            f"€{env.budget:>13,.2f} | "
            f"{acc:>8} | "
            f"{comp:>9} | "
            f"{queue_after:>5} | "
            f"{reward:>8.4f}"
        )

    # ── Step 5: Final summary ─────────────────────────────────────────────────
    print("\n==============================================")
    print("             SIMULATION ENDED                 ")
    print("==============================================")
    print(f"Starting Budget:       €{env.INITIAL_BUDGET:>12,.2f}")
    print(f"Final Account Balance: €{env.budget:>12,.2f}")
    print(f"Total Orders Accepted: {total_accepted}")
    print(f"Total Orders Completed:{total_completed}")
    if env.accepted_orders:
        print(f"Orders Still In Queue: {len(env.accepted_orders)}  <- unfinished")

    profit = env.budget - env.INITIAL_BUDGET
    print()
    if terminated:
        print("Termination reason:    BANKRUPTCY (budget < 0)")
    else:
        print("Termination reason:    Time horizon reached (Month 12 complete)")
    if profit > 0:
        print(f"Strategy Result:       SUCCESS  +€{profit:,.2f}")
    else:
        print(f"Strategy Result:       LOSS     -€{abs(profit):,.2f}")
    print("==============================================\n")
    print("Full decision log written to: manexma_inference.log")


if __name__ == "__main__":
    run_inference()
