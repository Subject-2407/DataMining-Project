# Big Walk review dashboard

From the repository root in PowerShell, run

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r dashboard/requirements.txt
.\.venv\Scripts\python.exe dashboard/app.py
```

Open [the local dashboard](http://127.0.0.1:8501). Use `--port 8502` if the default port is occupied. The server reads the repository's Parquet files, annotation CSVs, scrape manifest, and executed notebook outputs at startup from the repository. Use --project-root to specify a different project path. Plotly and the banner are served locally.

In **Review browser**, click **November · 6h** to see the event in six-hour bins. The two sides of the histogram have independent count scales. Click a coral bar to read the negative recommendations in that interval, or drag horizontally to select complete UTC bins. **Review details** includes the cleaned text, VADER score, phase, and any gold annotation or candidate suggestion.

**Analysis** links phase totals and sentiment counts to their matching reviews. Its shock, recovery, predicted stance, and model comparison tables come from the full-snapshot notebook outputs. **Raw data** shows and exports reviews whose IDs are absent from the cleaned corpus. The raw reader omits the Steam account ID column.

In **November · 6h**, select the peak annotation to open every negative recommendation in the peak bin. A review marked **Edited after this interval** displays the UTC timestamp of its last update. Review text comes from the saved snapshot.

Under **Analysis → Shock and recovery**, download the labeled negative peak reviews. The export and review details identify each annotation’s source. The dashboard joins the follow-up labels by review ID and exact text. The saved model results reflect the notebook’s original training and evaluation.

## Browser verification

With the server running, execute these commands in a second PowerShell window from the repository root.

```powershell
.\.venv\Scripts\python.exe -m pip install playwright
.\.venv\Scripts\python.exe -m playwright install chromium
.\.venv\Scripts\python.exe dashboard/browser_check.py
```

The browser check covers the P2 drill-down, details, filter reset, pagination, literal text search, chart selection, sentiment drill-down, raw download, and a 375-pixel viewport. Set `DASHBOARD_URL` for a different local port or `CHROMIUM_PATH` for an existing Chromium executable.

## Predicted and verified stance

Use **Predicted stance** to browse the reconstructed notebook model’s estimates across the cleaned corpus. Choose **No human label** under **Verified stance** to restrict the feed to reviews without a human annotation. Model estimates use the local snapshot-matched prediction index. The follow-up annotations are available for comparison and were collected after training.

The review browser defaults to all cleaned reviews. Select **All annotated** or a specific verified stance to browse populated gold labels. The count includes original gold labels and the follow-up peak annotations. Analysis shows the executed notebook’s aggregate model predictions and held-out scores.

Game banner artwork by House House, from the [Big Walk Steam store page](https://store.steampowered.com/app/1478500/Big_Walk/).

