# Stock Movement Profile

Stock Movement Profile is a quantitative analytics tool that transforms raw market data into structured insights on price behavior, probabilities, and trading edge.

It is designed to help traders to do **data-driven, probabilistic thinking** anlysis.

---

## Overview

Instead of predicting markets, it analyzes:

* How price behaves under specific setups based on historic patterns
* The distribution of outcomes
* The probability of different scenarios

---

## Core Features

### Market Analytics

* Open-to-Close and Close-to-Close returns
* Gap analysis and overnight behavior
* Intraday range and volatility
* Close vs Range (CVR) positioning
* Distribution metrics (mean, std, skew, kurtosis)

---

### Pattern Analysis

Identifies and evaluates recurring setups such as:

* Open = High / Open = Low
* Gap Up / Gap Down
* Inside Day (compression)
* Strong trend days
* Wide and narrow range conditions

Each setup includes:

* Historical win rate
* Average forward return
* Risk distribution (percentiles)
* Frequency of occurrence

---

### Probability & Risk

* Probability of positive close
* Gap fill tendencies
* Conditional outcomes based on prior structure
* Monte Carlo simulations for forward scenarios
* VaR and Expected Shortfall (CVaR)

---

### Regime Detection

* Volatility classification (compressed / normal / expanded)
* Market structure segmentation using clustering

---

## Setup & Run

```bash
python install.py
python server.py
```

Open in browser:

```
http://localhost:5000
```

---

## Project Structure

```
server.py        # analytics engine + API
install.py       # dependency installer
dashboard.html   # frontend interface
```

---

## Use Cases

* Validating trading setups using historical data
* Understanding risk and return distributions
* Building probabilistic trading frameworks
* Analyzing intraday structure and behavior

---

## Limitations

* Based on OHLC data (not tick-level precision)
* Historical patterns may not always persist
* No execution or brokerage integration

---

## Builder

**Yash Sarawgi**
CFTe | CMT Level III
Trader & Equity Research

---

## Disclaimer

This project is intended for educational and research purposes only.
It does not constitute financial advice or trading recommendations.

---

## Contributing

Contributions, improvements, and feature requests are welcome.

If you find this project useful, consider starring the repository.

---

## License & Usage Restrictions

This repository is licensed under CC BY-NC 4.0.

See the LICENSE file for details.
