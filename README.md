# Contextual and Non-Stationary Multi-Armed Bandits for Dynamic Content Personalization

Assignment 1 for GOOP 3210 Reinforcement Learning for Big Data. **Student ID: 241748**

This project treats content recommendation as a contextual bandit. It implements **Linear ε-Greedy**, **LinUCB** and **Linear Thompson Sampling** from scratch in NumPy and compares them with a classical ε-Greedy baseline in three environments: stationary, sudden shift and gradual drift.

## Individual configuration (generated from the Student ID)
| K | D | T | SHIFT | DRIFT | EPSILON | C |
|---|---|---|---|---|---|---|
| 13 | 4 | 20 000 | 11 140 | 0.015 | 0.15 | 1.0 |

## Repository contents
| Path | Contents |
|---|---|
| `Assignment1_RF_241748.ipynb` | Executable notebook covering all tasks, with outputs |
| `Assignment1_RF_241748.pdf` | Report: settings, results, figures, discussion, conclusions and full code |
| `dataset_run0_all_environments.csv` | Generated dataset, run 0, all three environments: contexts `x1..x4`, true click probabilities `p_arm*`, potential outcomes `outcome_arm*` |
| `synthetic_log_shift_run0.csv` | Synthetic log for Task 1: contexts and potential outcomes (sudden shift, run 0) |
| `table1.csv`, `table2.csv`, `env_summary.csv`, `adaptation.csv`, `drift_phases.csv` | Table 1, Table 2 and the adaptation analysis |
| `fig1`–`fig5` (.png) | Cumulative reward, cumulative regret, running average reward, rolling CTR, true and estimated probabilities |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Assignment1_RF_241748.ipynb   # then Run All (about 1–2 minutes on a CPU)
```
All randomness comes from the Student ID, so a re-run reproduces every number. The notebook also runs in Google Colab.

## Results
### Table 1. Final performance (mean ± std over five runs)
| Environment | Algorithm | Reward | Regret | CTR (%) |
|---|---|---|---|---|
| Stationary | Classical ε-Greedy | 15593 ± 2493 | 1700 ± 556 | 77.96 ± 12.47 |
| Stationary | Linear ε-Greedy | 16119 ± 1916 | 1220 ± 181 | 80.60 ± 9.58 |
| Stationary | LinUCB | 17037 ± 1933 | 281 ± 54 | 85.18 ± 9.66 |
| Stationary | Linear TS | 16286 ± 1924 | 1055 ± 76 | 81.43 ± 9.62 |
| Sudden shift | Classical ε-Greedy | 14475 ± 1106 | 3185 ± 981 | 72.38 ± 5.53 |
| Sudden shift | Linear ε-Greedy | 14791 ± 974 | 2858 ± 557 | 73.96 ± 4.87 |
| Sudden shift | LinUCB | 16624 ± 1165 | 1019 ± 338 | 83.12 ± 5.83 |
| Sudden shift | Linear TS | 15089 ± 814 | 2521 ± 437 | 75.44 ± 4.07 |
| Gradual drift | Classical ε-Greedy | 17349 ± 1155 | 1906 ± 618 | 86.75 ± 5.78 |
| Gradual drift | Linear ε-Greedy | 17443 ± 978 | 1837 ± 446 | 87.22 ± 4.89 |
| Gradual drift | LinUCB | 18741 ± 826 | 536 ± 264 | 93.70 ± 4.13 |
| Gradual drift | Linear TS | 17969 ± 845 | 1313 ± 301 | 89.85 ± 4.23 |

### Table 2. Sensitivity analysis (sudden shift, * = individual default)
| Algorithm | Parameter | Value | Regret | CTR (%) |
|---|---|---|---|---|
| Linear ε-Greedy | ε | 0.05 | 2063.2 | 77.92 |
| Linear ε-Greedy | ε | 0.1 | 2564.7 | 75.51 |
| Linear ε-Greedy | ε | 0.15 * | 2858.4 | 73.96 |
| LinUCB | c | 0.5 | 1714.6 | 79.63 |
| LinUCB | c | 1 * | 1018.8 | 83.12 |
| LinUCB | c | 2 | 1209.4 | 82.19 |
| Linear TS | v | 0.5 | 2004.4 | 78.05 |
| Linear TS | v | 1 * | 2521.2 | 75.44 |
| Linear TS | v | 2 | 3829.9 | 68.87 |

### Figures
![Cumulative regret](fig2_regret.png)
![Rolling CTR](fig4_rolling.png)

The rest are in `fig1_reward.png`, `fig3_average.png`, `fig5_probabilities.png` and in the report.

## Conclusions
* LinUCB had the lowest regret in all three environments; its stationary CTR was 85.2%, against 78.0% for the classical baseline.
* A sudden preference change hurts every method. Recovery is slow because the models never discount old observations.
* Exploration strength matters: the best tested values were ε = 0.05, c = 1 and v = 0.5.
* Discounted or sliding-window LinUCB would be the next step for a platform where tastes change.

## References
1. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.), Chapter 2.
2. Li, L., Chu, W., Langford, J., & Schapire, R. E. (2010). A contextual-bandit approach to personalized news article recommendation. *WWW 2010*.
3. Agrawal, S., & Goyal, N. (2013). Thompson sampling for contextual bandits with linear payoffs. *ICML 2013*.
