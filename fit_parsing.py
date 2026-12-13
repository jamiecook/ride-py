import numpy as np
import pandas as pd

from fitparse import FitFile
import zipfile
import io

def fitfile_from_zip(zip_path):
    with zipfile.ZipFile(zip_path, 'r') as z:
        fit_names = [n for n in z.namelist() if n.endswith('.fit')]
        if not fit_names:
            raise ValueError('No .fit file found in zip archive.')
        with z.open(fit_names[0]) as f:
            return FitFile(io.BytesIO(f.read()))

def load_steps(fitfile):

    workout_steps = [to_simple_step(m) for m in fitfile.get_messages("workout_step")]
    steps_df = expand_steps(workout_steps)
    # raw = [s for s in raw if s["message_index"] is not None]
    # raw = sorted(raw, key=lambda x: x["message_index"])

    steps_df = steps_df.copy().sort_values('step_exec_index').reset_index(drop=True)
    steps_df['target_mid'] = (pd.to_numeric(steps_df['target_low'], errors='coerce') + pd.to_numeric(steps_df['target_high'], errors='coerce')) / 2.0
    steps_df['target_mid'] = steps_df['target_mid'].where(
        ~steps_df['target_mid'].isna(),
        pd.to_numeric(steps_df['target_low'], errors='coerce').combine_first(pd.to_numeric(steps_df['target_high'], errors='coerce'))
    )
    steps_df['duration_s'] = pd.to_numeric(steps_df['duration_time'], errors='coerce').fillna(0).clip(lower=1)
    return steps_df

def to_simple_step(message):
    v = message.get_values()
    return {
        "message_index": v.get("message_index"),
        "notes": v.get("notes"),
        "duration_type": v.get("duration_type"),
        "duration_time": v.get("duration_time"),
        "duration_step": v.get("duration_step"),
        "repeat_steps": v.get("repeat_steps"),
        "target_low": v.get("custom_target_value_low"),
        "target_high": v.get("custom_target_value_high"),
        "intensity": v.get("intensity"),
    }


def expand_steps(raw_steps):
    expanded = []
    by_idx = {s["message_index"]: s for s in raw_steps}

    for s in raw_steps:
        if s["duration_type"] == "repeat_until_steps_cmplt":
            start_idx = s["duration_step"]
            rep = int(s["repeat_steps"] or 0)
            end_idx = s["message_index"] - 1
            block = [by_idx[i] for i in range(start_idx, end_idx + 1) if i in by_idx]

            # FIT repeat_steps is interpreted as total executions, including first pass.
            # Since the block is already emitted once in sequence, add only (rep - 1) extra passes.
            extra_repeats = max(0, rep - 1)
            for k in range(extra_repeats):
                for b in block:
                    b2 = dict(b)
                    b2["repeat_controller_index"] = s["message_index"]
                    b2["repeat_iteration"] = k + 1
                    expanded.append(b2)
        else:
            s2 = dict(s)
            s2["repeat_controller_index"] = None
            s2["repeat_iteration"] = 0
            expanded.append(s2)

    # Keep only executable timed steps
    ex = [s for s in expanded if s["duration_type"] == "time" and s["duration_time"] is not None]
    steps_df = pd.DataFrame(ex).reset_index(drop=True)
    steps_df["duration_time"] = pd.to_numeric(steps_df["duration_time"], errors="coerce")
    steps_df = steps_df.dropna(subset=["duration_time"]).copy()

    steps_df["step_exec_index"] = np.arange(len(steps_df))
    steps_df["step_start_s"] = steps_df["duration_time"].cumsum().shift(fill_value=0.0)
    steps_df["step_end_s"] = steps_df["step_start_s"] + steps_df["duration_time"]
    return steps_df

def load_laps(fitfile):
    laps = []
    for m in fitfile.get_messages('lap'):
        v = m.get_values()
        laps.append({
            'lap_index': v.get('message_index'),
            'start_time': v.get('start_time'),
            'end_time': v.get('timestamp'),
            'lap_trigger': v.get('lap_trigger'),
            'duration_s': pd.to_numeric(v.get('total_timer_time'), errors='coerce'),
            'avg_power': pd.to_numeric(v.get('avg_power'), errors='coerce'),
            'max_power': pd.to_numeric(v.get('max_power'), errors='coerce'),
            'normalized_power': pd.to_numeric(v.get('normalized_power'), errors='coerce'),
        })

    lap_df = pd.DataFrame(laps).sort_values('start_time').reset_index(drop=True)
    lap_df = lap_df[lap_df['duration_s'].notna() & (lap_df['duration_s'] > 0)].copy()
    lap_df['avg_power'] = lap_df['avg_power'].fillna(0)

    if lap_df.empty:
        raise ValueError('No lap data found; cannot use lap-based alignment fallback.')

    return lap_df


def align_steps_to_laps(planned, lap_df):
    # Prefix sums for fast segment scoring
    lap_dur = lap_df['duration_s'].to_numpy(dtype=float)
    lap_pow = lap_df['avg_power'].to_numpy(dtype=float)
    pref_d = np.concatenate([[0.0], np.cumsum(lap_dur)])
    pref_pw = np.concatenate([[0.0], np.cumsum(lap_pow * lap_dur)])

    plan_d = planned['duration_s'].to_numpy(dtype=float)
    plan_t = planned['target_mid'].to_numpy(dtype=float)

    wd = 1.0  # duration mismatch weight
    wp = 0.8  # power mismatch weight
    missing_target_penalty = 0.15

    n = len(planned)
    m = len(lap_df)
    if m < n:
        print(f'Warning: fewer laps ({m}) than planned steps ({n}); some steps cannot be uniquely mapped.')
    # plt.plot(planned['duration_time'], label='Planned Step Durations', linewidth=2, marker='o')
    # plt.plot(lap_df['duration_s'], label='Planned Step Durations')

    inf = 1e18
    dp = np.full((n + 1, m + 1), inf)
    prev_cut = np.full((n + 1, m + 1), -1, dtype=int)
    dp[0, 0] = 0.0

    # Each step must consume at least one lap. Any extra laps are absorbed by nearby steps.
    for i in range(1, n + 1):
        j_min = i
        j_max = m - (n - i)
        if j_min > j_max:
            continue
        for j in range(j_min, j_max + 1):
            best = inf
            best_k = -1
            for k in range(i - 1, j):
                if dp[i - 1, k] >= inf:
                    continue
                seg_d = pref_d[j] - pref_d[k]
                if seg_d <= 0:
                    continue
                seg_p = (pref_pw[j] - pref_pw[k]) / seg_d

                dur_cost = abs(seg_d - plan_d[i - 1]) / max(plan_d[i - 1], 1.0)
                if np.isnan(plan_t[i - 1]):
                    pow_cost = missing_target_penalty
                else:
                    pow_cost = abs(seg_p - plan_t[i - 1]) / max(plan_t[i - 1], 1.0)

                cost = dp[i - 1, k] + wd * dur_cost + wp * pow_cost
                if cost < best:
                    best = cost
                    best_k = k

            dp[i, j] = best
            prev_cut[i, j] = best_k

    if not np.isfinite(dp[n, m]):
        raise ValueError('Could not align planned steps to laps with current constraints.')

    # Backtrack segment boundaries: step i maps laps [k, j)
    segments = []
    j = m
    for i in range(n, 0, -1):
        k = prev_cut[i, j]
        if k < 0:
            raise ValueError('Backtracking failed during lap alignment.')
        segments.append((i - 1, k, j))
        j = k
    segments.reverse()

    rows = []
    for step_i, k, j in segments:
        chunk = lap_df.iloc[k:j]
        seg_d = chunk['duration_s'].sum()
        seg_avg_p = (chunk['avg_power'] * chunk['duration_s']).sum() / max(seg_d, 1.0)
        seg_np = (np.average(np.power(chunk['avg_power'].to_numpy(dtype=float), 4), weights=chunk['duration_s'].to_numpy(dtype=float))) ** 0.25

        rows.append({
            'step_exec_index': int(planned.iloc[step_i]['step_exec_index']),
            'step_msg_index': planned.iloc[step_i]['message_index'],
            'notes': planned.iloc[step_i]['notes'],
            'target_low': planned.iloc[step_i]['target_low'],
            'target_high': planned.iloc[step_i]['target_high'],
            'duration_s': planned.iloc[step_i]['duration_s'],
            'actual_duration_s': float(seg_d),
            'actual_avg_power': float(seg_avg_p),
            'actual_max_power': float(chunk['max_power'].max()) if chunk['max_power'].notna().any() else float(chunk['avg_power'].max()),
            'actual_np_proxy': float(seg_np),
            'lap_count': int(len(chunk)),
            'lap_start_index': int(chunk.index.min()),
            'lap_end_index': int(chunk.index.max()),
            'start_ts': chunk['start_time'].min(),
            'end_ts': chunk['end_time'].max(),
        })

    step_power = pd.DataFrame(rows).sort_values('step_exec_index').reset_index(drop=True)
    print(f'Aligned {len(step_power)} steps across {len(lap_df)} laps (lap-based fallback).')
    return step_power