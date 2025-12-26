import pandas as pd
import numpy as np
from scipy.stats import linregress
import itertools
#############
#                           Event                  currnet > threshold
#                           Binned activity        number of events per bin
#                           Avalanche size         sum of event counts in bins
#                           Avalanche duration     number of bins


file_path = 'input.xlsx'  # Update this with your file path

sheet_name = 'Sheet1'  # Update sheet name if needed
column_name = 'dg/dt'

# Read data
df = pd.read_excel(file_path, sheet_name=sheet_name)
current = df[column_name].values
dt = 0.4  # Time step in ms (adjust to your setup)
time = np.arange(len(current)) * dt

# === 2. Thresholding to Detect Events ===
threshold = 15.6e-6  # Set your current threshold
event_mask = current > threshold
event_times = time[event_mask]  # timestamps of detected events

# === 3. Calculate Average Inter-Event Interval (IEI) ===
if len(event_times) < 2:
    raise ValueError("Not enough events above threshold to compute IEI.")
iei = np.diff(event_times)
mean_iei = np.mean(iei)
bin_width = mean_iei

print(f"Average IEI = {mean_iei:.4f} ms → Bin width set to {bin_width:.4f} ms")

# === 4. Bin Events (Count number of events per bin) ===
start_time = time[0]
end_time = time[-1]
bin_edges = np.arange(start_time, end_time + bin_width, bin_width)

# Histogram of event counts
binned_events, _ = np.histogram(event_times, bins=bin_edges)

# === 5. Avalanche Detection ===
avalanches = []
avalanche_traces = []  # New: to store each avalanche's per-bin event counts
curr_size = 0
curr_duration = 0
curr_trace = []
in_avalanche = False
start_idx = None

for i, count in enumerate(binned_events):
    if count > 0:
        if not in_avalanche:
            in_avalanche = True
            start_idx = i
            curr_trace = []
        curr_size += count
        curr_duration += 1
        curr_trace.append(count)
    elif in_avalanche:
        # End of avalanche
        avalanches.append((curr_duration, curr_size))
        avalanche_traces.append(curr_trace)
        curr_size = 0
        curr_duration = 0
        curr_trace = []
        in_avalanche = False

# Capture the last one if data ends in activity
if in_avalanche and curr_duration > 0:
    avalanches.append((curr_duration, curr_size))
    avalanche_traces.append(curr_trace)

# === 6. Format Avalanche Data ===
aval_df = pd.DataFrame(avalanches, columns=["Duration (bins)", "Size (event count)"])

# Average size per duration
avg_size_df = (
    aval_df.groupby("Duration (bins)")["Size (event count)"]
    .mean()
    .reset_index()
    .rename(columns={"Size (event count)": "AvgSize"})
)

# Filter out zero or negative values (for safe log10)
avg_size_df_log = avg_size_df[
    (avg_size_df["Duration (bins)"] > 0) & (avg_size_df["AvgSize"] > 0)
].copy()

# Add log10 columns
avg_size_df_log["log10(Duration)"] = np.log10(avg_size_df_log["Duration (bins)"])
avg_size_df_log["log10(AvgSize)"] = np.log10(avg_size_df_log["AvgSize"])

# === 7. Format Avalanche Traces (Event counts per bin) ===
max_len = max(len(trace) for trace in avalanche_traces)
padded_traces = [trace + [np.nan] * (max_len - len(trace)) for trace in avalanche_traces]

# Create DataFrame: rows = avalanches, columns = time bins
avalanche_matrix_df = pd.DataFrame(
    padded_traces,
    columns=[f"Bin {i+1}" for i in range(max_len)]
)
avalanche_matrix_df.index.name = "Avalanche Index"

# === 8. Sort Avalanches by Duration ===
# Combine traces and durations
duration_trace_pairs = list(zip([a[0] for a in avalanches], avalanche_traces))

# Sort by duration
duration_trace_pairs.sort(key=lambda x: x[0])  # Sort by duration

# Unzip back
sorted_durations, sorted_traces = zip(*duration_trace_pairs)

# Pad sorted traces
max_len_sorted = max(len(trace) for trace in sorted_traces)
padded_sorted_traces = [
    trace + [np.nan] * (max_len_sorted - len(trace)) for trace in sorted_traces
]
sorted_matrix_df = pd.DataFrame(
    padded_sorted_traces,
    columns=[f"Bin {i+1}" for i in range(max_len_sorted)]
)
sorted_matrix_df.insert(0, "Duration (bins)", sorted_durations)
sorted_matrix_df.index.name = "Avalanche Index"

# === 9. Average Shape per Duration ===
# Group by duration
avg_shapes = {}
for duration, group in itertools.groupby(duration_trace_pairs, key=lambda x: x[0]):
    traces = [t for _, t in group]
    # Pad to length `duration`
    padded = [t + [np.nan] * (duration - len(t)) for t in traces]
    mean_trace = np.nanmean(padded, axis=0)
    avg_shapes[duration] = mean_trace

# Format as DataFrame
max_duration = max(avg_shapes.keys())
avg_shape_df = pd.DataFrame(
    [avg_shapes[d] for d in sorted(avg_shapes.keys())],
    index=[f"{d} bins" for d in sorted(avg_shapes.keys())]
)
avg_shape_df.columns = [f"Bin {i+1}" for i in range(avg_shape_df.shape[1])]
avg_shape_df.index.name = "Duration"

# === 6.1 PDF for Size (Linear Bins) ===
size_values = aval_df["Size (event count)"].values
size_bins_lin = np.arange(1, size_values.max() + 2) 
size_hist_lin, size_edges_lin = np.histogram(size_values, bins=size_bins_lin, density=True) 
size_centers_lin = (size_edges_lin[:-1] + size_edges_lin[1:]) / 2  
size_pdf_lin_df = pd.DataFrame({"Size": size_centers_lin, "PDF": size_hist_lin})

# === 6.2 PDF for Size (Log Bins) ===
size_values_pos = size_values[size_values > 0]
num_bins_log = 20  # You can tune this for resolution
size_min = size_values_pos.min()
size_max = size_values_pos.max()
size_bins_log = np.logspace(np.log10(size_min), np.log10(size_max), num=num_bins_log)
size_hist_log, size_edges_log = np.histogram(size_values_pos, bins=size_bins_log, density=True)
size_centers_log = (size_edges_log[:-1] + size_edges_log[1:]) / 2
nonzero_mask = (size_hist_log >0) & (size_centers_log >0)
size_hist_log_nz = size_hist_log[nonzero_mask]
size_centers_log_nz = size_centers_log[nonzero_mask]
log_hist = np.log10(size_hist_log_nz)
log_centers = np.log10(size_centers_log_nz)
size_pdf_log_df = pd.DataFrame({"Size (log)": size_centers_log_nz, "PDF": size_hist_log_nz, "log(size)": log_centers, "log(PDF)": log_hist})

# === 6.3 PDF for Duration (Linear Bins) ===
duration_values = aval_df["Duration (bins)"].values
duration_bins_lin = np.arange(1, duration_values.max() + 2)
duration_hist_lin, duration_edges_lin = np.histogram(duration_values, bins=duration_bins_lin, density=True)
duration_centers_lin = (duration_edges_lin[:-1] + duration_edges_lin[1:]) / 2
duration_pdf_lin_df = pd.DataFrame({"Duration": duration_centers_lin, "PDF": duration_hist_lin})

# === 6.4 PDF for Duration (Log Bins) ===
duration_values_pos = duration_values[duration_values > 0]
duration_min = duration_values_pos.min()
duration_max = duration_values_pos.max()
duration_bins_log = np.logspace(np.log10(duration_min), np.log10(duration_max), num=num_bins_log)
duration_hist_log, duration_edges_log = np.histogram(duration_values_pos, bins=duration_bins_log, density=True)
duration_centers_log = (duration_edges_log[:-1] + duration_edges_log[1:]) / 2
nonzero_mask_2 = (duration_hist_log >0) & (duration_centers_log >0)
duration_hist_log_nz = duration_hist_log[nonzero_mask_2]
duration_centers_log_nz = duration_centers_log[nonzero_mask_2]
log_hist_2 = np.log10(duration_hist_log_nz)
log_centers_2 = np.log10(duration_centers_log_nz)
duration_pdf_log_df = pd.DataFrame({"Duration (log)": duration_centers_log_nz, "PDF": duration_hist_log_nz, "log(duration)": log_centers_2, "log(PDF)": log_hist_2})

from scipy.stats import linregress

# 1. Slope from log10(Duration) vs. log10(AvgSize)
slope1, intercept1, r1, p1, stderr1 = linregress(
    avg_size_df_log["log10(Duration)"], avg_size_df_log["log10(AvgSize)"]
)

# 2. Slope from log10(Size) vs. log10(PDF)
slope2, intercept2, r2, p2, stderr2 = linregress(
    np.log10(size_centers_log_nz), np.log10(size_hist_log_nz)
)

# 3. Slope from log10(Duration) vs. log10(PDF)
slope3, intercept3, r3, p3, stderr3 = linregress(
    np.log10(duration_centers_log_nz), np.log10(duration_hist_log_nz)
)

# Create a DataFrame to hold slope info
slope_df = pd.DataFrame({
    "Relationship": [
        "AvgSize vs Duration",
        "Size PDF",
        "Duration PDF"
    ],
    "Slope": [slope1, slope2, slope3],
    "Intercept": [intercept1, intercept2, intercept3],
    "R_squared": [r1**2, r2**2, r3**2],
    "p_value": [p1, p2, p3],
    "stderr": [stderr1, stderr2, stderr3]
})

# === 7. Export Results ===
with pd.ExcelWriter("avalanche_analysis_results.xlsx") as writer:
    df.to_excel(writer, sheet_name="OriginalCurrent", index=False)
    pd.DataFrame({"Time (ms)": time, "Event (binary)": event_mask.astype(int)}).to_excel(writer, sheet_name="EventMask", index=False)
    pd.DataFrame({"BinIndex": np.arange(len(binned_events)), "EventCount": binned_events}).to_excel(writer, sheet_name="BinnedEvents", index=False)
    aval_df.to_excel(writer, sheet_name="Avalanches", index=False)
    avg_size_df.to_excel(writer, sheet_name="AvgSizePerDuration", index=False)
    avg_size_df_log.to_excel(writer, sheet_name="AvgSizePerDuration_Log", index=False)
    avalanche_matrix_df.to_excel(writer, sheet_name="Avalanche_Event_Traces", index=True)
    sorted_matrix_df.to_excel(writer, sheet_name="SortedAvalanches", index=True)
    avg_shape_df.to_excel(writer, sheet_name="MeanShapePerDuration", index=True)
    size_pdf_lin_df.to_excel(writer, sheet_name="PDF_Size_Linear", index=False)
    size_pdf_log_df.to_excel(writer, sheet_name="PDF_Size_Log", index=False)
    duration_pdf_lin_df.to_excel(writer, sheet_name="PDF_Duration_Linear", index=False)
    duration_pdf_log_df.to_excel(writer, sheet_name="PDF_Duration_Log", index=False)
    slope_df.to_excel(writer, sheet_name="LogLog_LinearFits", index=False)
