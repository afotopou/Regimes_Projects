# Repository Structure

This repository contains the python notebooks used in the Economic Regimes related projects. Refer to the REPORTS-PUBLICATIONS repo for details. 

# List of Projects

**Regimes Original**

The regimes original folder contains files needed to reproduce as close as possible the results of the original paper by Mulliner et al.

[1] Mulliner, A., Harvey, C.~R., Xia, C., Fang, E., and Van Hemert, O. (2026).
Regimes. The Journal of Portfolio Management, 52(4), 6--25.
https://doi.org/10.3905/jpm.2025.1.798

**Regimes Extension: Factor Timing Portfolio Construction Based On Economic Similarity**

In this work we use economic state variables to determine historical period which are similar to the present. Our analysis is based on \cite{regimes}. We apply this similarity procedure in order to make predictions of the expected future return of assets.  As in the [1], depending on the sign of the predicted return we can take a log or short position. We extend this procedure though, by using statistical tests to reject or accept the predicted returns. This allows us to hold positions which are long, short or zero. We extend the fixed-quintile approach of Mulliner et al. by selecting, for each factor and month, the smallest similarity percentile compatible with the most recently observed factor return. Our procedure is a walkforward one where the historical similarity level (percentile) is not fixed but is statistically determined via a hypothesis testing. We also apply mean variance optimization using the predicted returns and comment on its characteristics. Before transaction costs, the gross-normalized long-short non-parametric strategy achieved higher cumulative returns and higher Sharpe and Sortino ratios than the equal-weight benchmark in all four evaluation periods.After round-trip transaction costs of 20 basis points, both the long-short and long-only versions of the nonparametric strategy earned higher cumulative returns than their respective equal-weight benchmarks in all four evaluation periods. Both versions also achieved higher Sharpe ratios than their benchmarks over 2005-2025 and 2015-2025, while their Sharpe ratios were lower over 1985-2025 and 1995-2025.

**Regimes RF BL: Mean Variance and Black-Litterman  Portfolio Construction Based On Economic Similarity**

We use the seven macro-financial indicators of [1] to forecast monthly returns on six U.S. equity factors and construct mean?variance and Black?Litterman portfolios. For each factor, we train a random forest that weights historical observations by their similarity to current economic conditions, their recency, and the magnitude of their realized return deviations from equilibrium. We estimate confidence in each forecast from the directional payoff of earlier out-of-sample forecasts with similar signed, standardized deviations from equilibrium. This confidence can be used to shrink the forecast toward equilibrium, determine the uncertainty assigned to a Black-Litterman view, or both. In monthly walk-forward backtests from February 2007 through January 2025, unshrunk forecasts produced the strongest long-short returns when recent observations remained in the training sample. The effect of shrinkage depended on portfolio constraints.
