# Chicago Air Quality Sensor Network Analysis

This project analyzes air quality data from Chicago's sensor network using open source data from the Socrata API.

## Setup Instructions

## Deploy to Vercel (Flask)

This folder is now configured for Vercel serverless deployment.

### Included deployment files

- [api/index.py](api/index.py): serverless entrypoint that exposes `app`
- [vercel.json](vercel.json): routes all paths to the Flask app
- [.vercelignore](.vercelignore): excludes local venv/notebooks from upload

### Deploy steps

1. Install and log in to Vercel CLI:
   - `npm i -g vercel`
   - `npx vercel login`
2. From this folder, deploy:
   - `npx vercel`
3. For production deploy:
   - `npx vercel --prod`

### Environment variables

- Optional: `SOCRATA_APP_TOKEN` (recommended for higher API limits)
- Required for the ACS Census overlay: `CENSUS_API_KEY`. Set it in the server environment (including Vercel project settings) or in the local project's `.env` file. An environment variable takes precedence over `.env`. Never commit the key.
- The Socrata token is optional; public access is used when it is omitted.

### Data freshness

- The workspace renders its map and controls before air-quality observations are fetched and processed. A loading message appears until the data is ready; use Retry if loading fails. Other overlays continue to load on demand.
- Air-quality requests use live Socrata data by default, both locally and on Vercel. Each active server process refreshes its observations on the first request after one hour; an open workspace also checks hourly. If the selected timestamp is the latest available, it advances to the latest observation after a refresh.
- If a refresh fails, the workspace keeps the last available in-memory observations, or uses the bundled cache on a cold start, and displays a cached-fallback warning. It retries on a subsequent data request after five minutes. If no data is available, the workspace reports an error instead.
- If Socrata is unavailable and no cache is present, the app stays up and returns an empty/null air-data state rather than failing function invocation.
- If air-quality data cannot be loaded, the workspace shows an unavailable-data message; check the server logs for the cause. The initial data request can still be slow on a cold start.
- In the workspace, use the timestamp arrows to navigate all bins with observations. Coverage is a warning threshold, not a navigation filter. Use Set start and Set end followed by Compare to graph population variance across sensor averages for all available bins between the endpoints, including both endpoints. Variance is in squared metric units; hover over a point to see its sensor count. Changing the metric or time-bin size clears the selection.
- Use the map's plus and minus buttons or the mouse wheel to zoom. Views, details, and filters are available in the workspace bar at the top; color scales float along the bottom of the map. Details appear below the map by default, including the station table in Weather view. On desktop, scroll within the details section to see longer reports; on mobile, scroll the page.
- Weather, Census, and energy layers call their public APIs on demand.
- Street network data is fetched on demand from OpenStreetMap through OSMnx. Vercel disables OSMnx's disk cache because the deployment filesystem is read-only; successfully loaded networks are cached in the active process.

The workspace reports whether the active data is live or cached fallback. "Live" means fetched from Socrata; the newest observation may itself be older. Vercel's filesystem is ephemeral, so refreshes affect only the active serverless instance; every cold start performs a direct Socrata request.

### Daily Data Refresh (Vercel Cron)

This app can refresh Chicago Open Data once per day using a protected internal endpoint.

- Cron path: `/internal/refresh-air-data`
- Cron schedule (UTC): `0 9 * * *` (daily)
- Auth: set `CRON_SECRET` in your Vercel project. Vercel Cron sends `Authorization: Bearer <CRON_SECRET>`.

Manual test (replace values):

```bash
curl -X POST "https://<your-vercel-domain>/internal/refresh-air-data" \
   -H "Authorization: Bearer <CRON_SECRET>"
```

Expected response includes:

- `ok`: refresh success flag
- `refreshed_at`: UTC time of refresh
- `latest_observation_time`: latest timestamp in dataset
- `rows`: ingested row count
- `sensors`: sensor catalog count

### 1. Virtual Environment

The virtual environment `SensorsNetwork_Venv` has been created. To activate it:

**Windows PowerShell:**
```powershell
.\SensorsNetwork_Venv\Scripts\Activate.ps1
```

**Windows Command Prompt:**
```cmd
SensorsNetwork_Venv\Scripts\activate.bat
```

### 2. Install Dependencies

All required packages are already installed. If you need to reinstall:

```bash
pip install -r requirements.txt
```

### 3. Configure Jupyter Kernel

To use this virtual environment as a Jupyter kernel:

```bash
python -m ipykernel install --user --name=SensorsNetwork_Venv --display-name "Python (SensorsNetwork)"
```

Then in Jupyter, select the kernel "Python (SensorsNetwork)" for the notebook.

## Project Structure

- `ChicagoAQI.ipynb` - Main analysis notebook
- `requirements.txt` - Python package dependencies
- `chicago_aqi_sensors_map.html` - Interactive sensor map (generated after running notebook)
- `chicago_aqi_interactive_timeseries.html` - Animated time-series visualization (generated after running notebook)

## Data Source

- **API**: Chicago Open Data Portal (Socrata)
- **Dataset ID**: xfya-dxtq
- **Reference**: https://dev.socrata.com/foundry/data.cityofchicago.org/xfya-dxtq

## Features

1. ✅ Load data from Socrata API
2. ✅ Display dataset head and basic statistics
3. ✅ Create interactive map with clickable sensors
4. ✅ **Time series data preprocessing** with time binning
5. ✅ **IDW (Inverse Distance Weighting) interpolation**
6. ✅ **Kriging interpolation**
7. ✅ **Interactive animated time-series visualization** with play/pause controls
8. ✅ **Statistics panel** (mean, std, min, max, quantiles)
9. ✅ **Quantile-based region filtering**
10. ✅ **Standalone HTML export** for sharing
11. 🔄 Network analysis (next step)
12. 🔄 Census data integration for socioeconomic analysis (next step)
13. 🔄 Spatiotemporal Graph Neural Network using tsl (next step)

## Usage

### Running the Notebook

1. Activate the virtual environment:
   ```powershell
   .\SensorsNetwork_Venv\Scripts\Activate.ps1
   ```

2. Open `ChicagoAQI.ipynb` in Jupyter

3. Run all cells to:
   - Load data from the API
   - Create static sensor map
   - Generate time-series preprocessing
   - Create interactive animated visualization with interpolation

### Interactive Features

- **Time Animation**: Use the play button or slider to animate through time
- **Interpolation Methods**: Switch between IDW and Kriging
- **Quantile Filtering**: Select quantile ranges to highlight specific air quality regions
- **Statistics Panel**: View real-time statistics (mean, std, min, max, quantiles)

### Output Files

- `chicago_aqi_sensors_map.html` - Static map with sensor locations
- `chicago_aqi_interactive_timeseries.html` - Standalone interactive animation (can be shared)

## Next Steps

1. Integrate census data for socioeconomic comparison
2. Add data quality metrics visualization
3. Export to Quarto/MyST format for document generation
4. Analyze sensor network structure
5. Implement spatiotemporal GNN using the tsl library
