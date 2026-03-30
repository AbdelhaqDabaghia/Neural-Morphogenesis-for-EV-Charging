# EnerTEF Neural Morphogenesis

## Turing-Inspired Reaction-Diffusion for EV Charging Coordination
## With Neural ODE Parameter Optimization on Real Data

### Project Structure

```
enertef-neural-morphogenesis/
├── README.md
├── requirements.txt
├── config/
│   └── topology.json          # Charger network topology
├── src/
│   ├── data_fetcher.py        # ACN-Data + ENTSO-E + PVGIS fetching
│   ├── rd_model.py            # Learnable RD parameters model
│   ├── training.py            # Training loop with Natural Gradient
│   └── utils.py               # Helper functions
└── notebooks/
    └── neural_morphogenesis.ipynb  # Main notebook (run this)
```

### Setup on SageMaker

1. Create a SageMaker Notebook Instance (`ml.t3.medium`)
2. Open JupyterLab
3. Open a Terminal and run:
   ```bash
   cd SageMaker
   git clone <your-repo-url> enertef-neural-morphogenesis
   cd enertef-neural-morphogenesis
   pip install -r requirements.txt
   ```
4. Open `notebooks/neural_morphogenesis.ipynb`
5. Select kernel: `conda_pytorch_p310`
6. Run all cells

### Data Sources

- **ACN-Data (Caltech)**: 44,164 real EV charging sessions
- **ENTSO-E**: Day-Ahead electricity prices (DE-LU zone)
- **PVGIS**: Solar PV generation (Dudelange, Luxembourg, 10 kWp)

### AWS Resources Used

- S3: `enertef-datalake-raw` (data storage)
- DynamoDB: `enertef-market-prices` (price data)
- SageMaker: Training environment

### IMPORTANT

- **Stop the notebook instance when not using it!** (0.05 EUR/hour)
- Data is saved to S3, so you can stop and restart without losing progress
"# Neural-Morphogenesis-for-EV-Charging" 
