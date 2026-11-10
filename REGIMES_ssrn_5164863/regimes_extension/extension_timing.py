"""
regimes_extension.extension_timing
==================================

Extended factor-timing methods built on top of ``regimes_original``.

The original notebook class is retained for compatibility, while functional
wrappers provide a cleaner API. ``optimal_percentile`` can be parallelized by
factor without changing the within-factor time ordering.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import warnings
import statsmodels.api as sm

from regimes_original import distance_econ








#used for zeros on non-parametric method
warnings.filterwarnings(
    "ignore",
    message="Exact p-value calculation does not work if there are zeros*"
)




class FactorTimingWeights:
    """
    Compute factor timing weights from economic similarity signals.

    Current Methods
    ---------------
    - simple():
        Replicates the original percentile-distance timing approach.
    - optimal_percentile():
        Scans for first percentile that predicts the correct return sign and uses it to predict next month.

    Notes
    -----
    Assumptions:
    - Economic variables indexed at month-start are treated as data known
      at the END of that same month.
    - The month-start index is therefore standardized to month-end.
    - FF6 factor returns are already month-end dated.
    - Economic conditions for month M are used to predict factor returns
      for month M+1.
    - weights at end of month M should be paired with returns of month M+1 when computing portfolio return. 
    """

    DEFAULT_FACTORS = [
        "MKT_RF",
        "SMB",
        "HML",
        "RMW",
        "CMA",
        "MOM",
    ]

    def __init__(
        self,
        ff6_df: pd.DataFrame,
        economic_variables_df: pd.DataFrame,
        factor_cols=None,
    ):
        self.ff6_df = ff6_df.copy()
        self.economic_variables_df = economic_variables_df.copy()

        self.factor_cols = (
            factor_cols
            if factor_cols is not None
            else self.DEFAULT_FACTORS
        )

        self._prepare_data()

    def _prepare_data(self):
        """
        Standardize indexes to month-end and sort.
        """

        self.ff6_df.index = (
            pd.to_datetime(self.ff6_df.index)
            .to_period("M")
            .to_timestamp("M")
        )

        self.economic_variables_df.index = (
            pd.to_datetime(self.economic_variables_df.index)
            .to_period("M")
            .to_timestamp("M")
        )

        self.ff6_df = self.ff6_df.sort_index()

        self.economic_variables_df = (
            self.economic_variables_df.sort_index()
        )

    # SIMPLE METHOD 

    def simple(
    self,
    start_date,
    percentile=20,
    distance_metric="euclidean",
    exclusion_months=36,
    ) -> pd.DataFrame:

        """
        Simple factor timing approach based on nearest economic states.
    
        percentile can be:
        - a single number, applied to all factors
        - a list/tuple/array with one percentile per factor

        distance_metric : {"euclidean", "mahalanobis"}, default "euclidean"
            Distance measure used to identify historically similar
            economic states.
        exclusion_months : int, default 36
            Exclude the most recent months before T from percentile selection.
        """
    
        ff6 = self.ff6_df.copy()
        econ = self.economic_variables_df.copy()
    
        start_date = (
            pd.to_datetime(start_date)
            .to_period("M")
            .to_timestamp("M")
        )
    
        # Convert percentile input into factor-specific mapping
        if np.isscalar(percentile):
            percentile_by_factor = {
                factor: percentile
                for factor in self.factor_cols
            }
        else:
            if len(percentile) != len(self.factor_cols):
                raise ValueError(
                    "percentile must be either a scalar or a list-like object "
                    f"with one value per factor. Got {len(percentile)} values "
                    f"for {len(self.factor_cols)} factors: {self.factor_cols}."
                )
    
            percentile_by_factor = dict(zip(self.factor_cols, percentile))
    
        econ_clean = econ.dropna(how="any")
    
        valid_dates = econ_clean.index.intersection(ff6.index)
        valid_dates = valid_dates[valid_dates >= start_date]
    
        weights_df = pd.DataFrame(
            index=valid_dates,
            columns=self.factor_cols,
            dtype=float,
        )

        predicted_factor_returns_df = pd.DataFrame(
            index=valid_dates,
            columns=self.factor_cols,
            dtype=float,
        )
    
        for T in valid_dates:
            distances_df = distance_econ(
                    econ_clean,
                    T,
                    distance_metric=distance_metric,
                )
            prediction_date = T + pd.offsets.MonthEnd(1)
    
            if distances_df.empty:
                continue
    
            exclusion_start = (
                pd.Timestamp(T)
                - pd.DateOffset(months=exclusion_months)
            )

            eligible_distances_df = distances_df.loc[
                distances_df.index < exclusion_start
            ].copy()

            if eligible_distances_df.empty:
                continue

            distances = eligible_distances_df["distance"].dropna()
    
            if distances.empty:
                continue
    
            for factor in self.factor_cols:
    
                factor_percentile = percentile_by_factor[factor]
    
                cutoff = np.percentile(
                    distances,
                    factor_percentile,
                )
    
                M_perc = eligible_distances_df.loc[
                    eligible_distances_df["distance"] <= cutoff
                ].index
    
                if len(M_perc) == 0:
                    continue
    
                factor_return_dates = (
                    pd.to_datetime(M_perc)
                    .to_period("M")
                    .to_timestamp("M")
                    + pd.offsets.MonthEnd(1)
                )
    
                factor_return_dates = factor_return_dates.intersection(
                    ff6.index
                )
    
                if len(factor_return_dates) == 0:
                    continue
    
                avg_future_return = ff6.loc[
                    factor_return_dates,
                    factor,
                ].mean()
    
                weights_df.loc[T, factor] = (
                    1 if avg_future_return > 0 else -1
                )
                predicted_factor_returns_df.loc[
                    prediction_date,
                    factor,
                ] = avg_future_return
    
        return weights_df, predicted_factor_returns_df


     
    # OPTIMIZED PERCENTILE METHOD

    def optimal_percentile(
            self,
            start_date,
            alpha=0.05,
            factor_cols=None,
            scan="average",
            predict="average",
            percentile_start=10,
            percentile_step=5,
            exclusion_months=36,
            macro_df=None,
            regression_cols=None,
            features_df=None,
            distance_cols=None,
            min_obs=None,
            distance_metric="euclidean",
        ):
            
        """
        Adaptive percentile timing rule.
        Uses different scan methods based on simple average comparison or normal/non-parametric test
        to determine optimal percentile for prediction.
        The most recent exclusion_months before each target date are excluded
        from distance-based percentile selection.

        Returns
        -------
        weights_df : pd.DataFrame
            Factor weights indexed by predicted return month.

        predicted_factor_returns_df : pd.DataFrame
            Predicted factor returns indexed by predicted return month.
        """

        if scan not in ["average", "normal", "non-parametric"]:
            raise ValueError("scan must be 'average', 'normal', or 'non-parametric'.")
    
        if predict not in[ "average", "regression"]:
            raise ValueError("Currently only predict='average' or 'regression' is supported.")
    
        ff6 = self.ff6_df.copy()
        econ = self.economic_variables_df.copy()
    
        ff6.index = (
            pd.to_datetime(ff6.index)
            .to_period("M")
            .to_timestamp("M")
        )
    
        econ.index = (
            pd.to_datetime(econ.index)
            .to_period("M")
            .to_timestamp("M")
        )
    
        ff6 = ff6.sort_index()
        econ = econ.sort_index()
    
        start_date = (
            pd.to_datetime(start_date)
            .to_period("M")
            .to_timestamp("M")
        )
    
        econ_clean = econ.dropna(how="any")
    
        valid_dates = econ_clean.index.intersection(ff6.index)
        valid_dates = valid_dates[valid_dates >= start_date]
        
        #debug 
        #print("valid_dates",valid_dates)
        
        prediction_dates = (
            pd.to_datetime(valid_dates)
            .to_period("M")
            .to_timestamp("M")
            + pd.offsets.MonthEnd(1)
        )
        
        prediction_dates = prediction_dates.intersection(ff6.index)
        
        #debug 
        #print("prediction_dates",prediction_dates)
        
        weights_df = pd.DataFrame(
            index=valid_dates,
            columns=self.factor_cols,
            dtype=float,
        )

        
        optimal_percentile_df = pd.DataFrame(
        index=valid_dates,
        columns=[f"{factor}_p_opt" for factor in self.factor_cols],
        dtype=float,
        )
    
        predicted_factor_returns_df = pd.DataFrame(
            index=prediction_dates,
            columns=self.factor_cols,
            dtype=float,
        )
    
        percentiles = range(percentile_start, 101, percentile_step)

         # REGRESSION METHOD

        def one_factor_regression_prediction_at_T(
            T,
            factor,
            percentile,
            ff6_df,
            economic_variables,
            macro_df=None,
            regression_cols=None,
            features_df=None,
            distance_cols=None,
            min_obs=None,
        ):
            """
            One-date, one-factor local regression.
        
            Uses economic_variables for distance selection.
            Uses macro_df for regression predictors.
            Predicts r_{factor, T+1} using X_T.
            """
        
            if macro_df is None:
                macro_df = economic_variables
        
            econ = economic_variables.copy()
            macro = macro_df.copy()
            ff6 = ff6_df.copy()
        
            econ.index = pd.to_datetime(econ.index).to_period("M").to_timestamp("M")
            macro.index = pd.to_datetime(macro.index).to_period("M").to_timestamp("M")
            ff6.index = pd.to_datetime(ff6.index).to_period("M").to_timestamp("M")
        
            econ = econ.sort_index()
            macro = macro.sort_index()
            ff6 = ff6.sort_index()
        
            T = pd.to_datetime(T).to_period("M").to_timestamp("M")
        
            if T not in econ.index or T not in macro.index:
                return np.nan, None
        
            if distance_cols is None:
                distance_cols = list(econ.columns)
            else:
                missing = [c for c in distance_cols if c not in econ.columns]
                if missing:
                    raise ValueError(f"distance_cols not found in economic_variables: {missing}")
        
            # -----------------------------
            # Choose regression cols for this factor
            # -----------------------------
            if features_df is not None:
        
                if factor not in features_df.columns:
                    raise ValueError(
                        f"features_df has no column named exactly '{factor}'."
                    )
        
                factor_regression_cols = (
                    features_df[factor]
                    .dropna()
                    .astype(str)
                    .tolist()
                )
        
                factor_regression_cols = list(dict.fromkeys(factor_regression_cols))
        
            elif isinstance(regression_cols, dict):
        
                if factor not in regression_cols:
                    raise ValueError(f"regression_cols dict has no key '{factor}'.")
        
                factor_regression_cols = list(regression_cols[factor])
        
            elif regression_cols is None:
        
                factor_regression_cols = list(macro.columns)
        
            else:
        
                factor_regression_cols = list(regression_cols)
        
            missing = [c for c in factor_regression_cols if c not in macro.columns]
            if missing:
                raise ValueError(
                    f"Regression columns for {factor} not found in macro_df: {missing}"
                )
        
            n_regressors = len(factor_regression_cols)
        
            if min_obs is None:
                min_obs = max(30, 5 * (n_regressors + 1))
        
            # -----------------------------
            # Historical dates before the exclusion window
            # -----------------------------
            exclusion_start = (
                pd.Timestamp(T)
                - pd.DateOffset(months=exclusion_months)
            )
            hist_dates = econ.index[econ.index < exclusion_start]
        
            if len(hist_dates) == 0:
                return np.nan, None
        
            hist_return_dates = hist_dates + pd.offsets.MonthEnd(1)
        
            valid_mask = (
                hist_return_dates.isin(ff6.index)
                & hist_dates.isin(macro.index)
            )
        
            hist_dates_valid = hist_dates[valid_mask]
        
            if len(hist_dates_valid) == 0:
                return np.nan, None
        
            # -----------------------------
            # Distance using economic_variables
            # -----------------------------

            distance_data = econ.loc[
                hist_dates_valid.union(pd.Index([T])),
                distance_cols,
            ].sort_index()
            
            distances_df = distance_econ(
                distance_data,
                T,
                distance_metric=distance_metric,
            )
            
            distances = distances_df["distance"]
            
            # Keep only dates that satisfy the regression-data restrictions
            distances = distances.loc[
            distances.index.intersection(hist_dates_valid)
            ]
            cutoff = np.percentile(distances, percentile)
            selected_dates = distances[distances <= cutoff].index
        
            if len(selected_dates) < min_obs:
                return np.nan, None
        
            # -----------------------------
            # Regression data
            # X_t from macro_df, y = r_{t+1}
            # -----------------------------
            X_reg = macro.loc[selected_dates, factor_regression_cols].copy()
        
            y_dates = selected_dates + pd.offsets.MonthEnd(1)
            y_reg = ff6.loc[y_dates, factor].copy()
            y_reg.index = selected_dates
        
            regression_data = pd.concat(
                [y_reg.rename("y"), X_reg],
                axis=1
            ).dropna()
        
            if len(regression_data) < min_obs:
                return np.nan, None
        
            y = regression_data["y"]
            X = regression_data[factor_regression_cols]
            X = sm.add_constant(X, has_constant="add")
        
            try:
                model = sm.OLS(y, X).fit()
            except Exception:
                return np.nan, None
        
            x_T_regression = macro.loc[T, factor_regression_cols]
        
            if x_T_regression.isna().any():
                return np.nan, model
        
            x0 = pd.DataFrame(
                [x_T_regression],
                columns=factor_regression_cols
            )
        
            x0 = sm.add_constant(x0, has_constant="add")
            x0 = x0[X.columns]
        
            predicted_return = float(model.predict(x0).iloc[0])
        
            return predicted_return, model
        

        def _normal_membership_test(x, y, alternative="two-sided"):
            """
            Test whether observation y is consistent with sample x
            under normality using a prediction t-statistic.
        
            H0: y comes from the same normal distribution as x
            """
        
            x = pd.Series(x).dropna()
        
            n = len(x)
        
            if n < 2:
                return np.nan, np.nan
        
            mean_x = x.mean()
            std_x = x.std(ddof=1)
        
            if std_x == 0 or pd.isna(std_x):
                return np.nan, np.nan
            ''' below we use corrected SE for statistics. you can drop the correction factor 1/\sqrt{n} if you 
            assume the mean and standard deviation  are known. Then the standard deviation of the sample is used 
            for the population \sigma. Practitioners us this. We use the more rigorous as described in 
            Casella and Berger
            Chapter on prediction intervals derives
            Hogg, McKean and Craig

            and
            
            Wackerly, Mendenhall and Scheaffer
            
            derive the same result.'''
            
            t_stat = (y - mean_x) / (std_x * np.sqrt(1 + 1 / n))
        
            df = n - 1
        
            if alternative == "greater":
                pvalue = 1 - stats.t.cdf(t_stat, df=df)
        
            elif alternative == "less":
                pvalue = stats.t.cdf(t_stat, df=df)
        
            elif alternative == "two-sided":
                pvalue = 2 * (1 - stats.t.cdf(abs(t_stat), df=df))
        
            else:
                raise ValueError("alternative must be 'greater', 'less', or 'two-sided'.")
        
            return t_stat, pvalue



        def _empirical_membership_test(x, y, alternative="two-sided"):
            """
            Non-parametric membership test using empirical CDF.
        
            H0: y is consistent with the empirical distribution of x.
            under H0 --> F(X) ~ Uniform(0,1)., where F the CDF of the distribution 
            (Probability Integral Transform)

            Scan:
            accept p if realized_return is not an extreme one-sided observation
            relative to the historical sample.
            
            Prediction:
            take a nonzero position only if zero is an extreme two-sided observation
            relative to the historical sample.

            
            """
        
            x = pd.Series(x).dropna()
        
            if len(x) == 0 or pd.isna(y):
                return np.nan, np.nan
        
            u = np.mean(x <= y)
        
            if alternative == "greater":
                pvalue = 1 - u
        
            elif alternative == "less":
                pvalue = u
        
            elif alternative == "two-sided":
                pvalue = 2 * min(u, 1 - u)
        
            else:
                raise ValueError(
                    "alternative must be 'greater', 'less', or 'two-sided'."
                )
        
            return u, pvalue

        def _empirical_zero_test(x, alpha=0.05):
            """
             Non-parametric empirical-CDF test for prediction.
            
            Tests whether zero is unusually low or unusually high relative
            to the selected historical return distribution.
        
            If zero is in the lower tail, returns are mostly positive -> +1.
            If zero is in the upper tail, returns are mostly negative -> -1.
            Otherwise -> 0.

            H0:
                Zero is not unusually located in the empirical distribution.

            H1:
                Zero is in one of the tails of the empirical distribution.
        
            Returns
            -------
            predicted_return : float
            weight : float
            pvalue : float
            """
        
            x = pd.Series(x).dropna()
        
            if len(x) == 0:
                return np.nan, np.nan, np.nan
        
            predicted_return = x.mean()
        
            # empirical percentile of zero
            u = np.mean(x <= 0.0)
        
            # two-sided empirical tail p-value
            pvalue = 2 * min(u, 1 - u)
        
            if pd.isna(pvalue) or pvalue >= alpha:
                weight = 0.0
        
            else:
                # zero is unusually low relative to x -> x mostly positive
                if u <= alpha / 2:
                    weight = 1.0
        
                # zero is unusually high relative to x -> x mostly negative
                elif u >= 1 - alpha / 2:
                    weight = -1.0
        
                else:
                    weight = 0.0
        
            return predicted_return, weight, pvalue        
        
        def _selected_returns(target_econ_date, percentile, factor):
            """
            For economic month target_econ_date M, find similar historical
            economic months (M-1...0) using distance_econ, then use factor returns
            of percentile in time range  (M,....1).
            """
        
            econ_window = econ_clean.loc[:target_econ_date]
            
        
            if target_econ_date not in econ_window.index:
                return pd.Series(dtype=float)
        
            distances_df = distance_econ(econ_window, target_econ_date)

            distances_df = distance_econ(
                econ_window,
                target_econ_date,
                distance_metric=distance_metric,
            )
            
            if distances_df.empty:
                return pd.Series(dtype=float)

            exclusion_start = (
                pd.Timestamp(target_econ_date)
                - pd.DateOffset(months=exclusion_months)
            )

            eligible_distances_df = distances_df.loc[
                distances_df.index < exclusion_start
            ].copy()

            if eligible_distances_df.empty:
                return pd.Series(dtype=float)
        
            distances = eligible_distances_df["distance"].dropna()
        
            if distances.empty:
                return pd.Series(dtype=float)
        
            cutoff = np.percentile(distances, percentile)
        
            M_perc = eligible_distances_df.loc[
                eligible_distances_df["distance"] <= cutoff
            ].index
        
            factor_return_dates = (
                pd.to_datetime(M_perc)
                .to_period("M")
                .to_timestamp("M")
                + pd.offsets.MonthEnd(1)
            )
             
            factor_return_dates = factor_return_dates.intersection(ff6.index)

            
            if len(factor_return_dates) == 0:
                return pd.Series(dtype=float)
        
            return ff6.loc[factor_return_dates, factor].dropna()

    
    
        def _scan_accepts(x, realized_return):
            """
            Decide whether historical returns x agree with realized_return.
            x contains historical data before T-1 (T-2.....0)
            these give prediction for end of T-1 month
            and are compared with the realized return in month T.
            """
    
            x = pd.Series(x).dropna()
            
    
            if len(x) == 0:
                return False
    
            avg = x.mean()

            #debug
            #print("Average of sample is",avg)
            #print("Realized return is",realized_return)
    
            if scan == "average":
                return np.sign(avg) == np.sign(realized_return)
    
            if len(x) < 2:
                return False
    
            if realized_return >= 0:
                alternative = "greater"
            else:
                alternative = "less"
    
            if scan == "normal": 
                t_stat, pvalue = _normal_membership_test(
                x,
                realized_return,
                alternative=alternative,
                )
                return (not pd.isna(pvalue) and pvalue > alpha )
            
            if scan == "non-parametric":

                u, pvalue = _empirical_membership_test(
                    x=x,
                    y=realized_return,
                    alternative=alternative,
                )

                return not pd.isna(pvalue) and pvalue > alpha
    
        def _prediction_weight(x):
            """
            Convert selected historical returns into predicted return and weight.
            for time T, x should contain historical data (T-1...0)
            this will predict the return for end of time T+1
            """
    
            x = pd.Series(x).dropna()
    
            if len(x) == 0:
                return np.nan, np.nan
    
            predicted_return = x.mean()
    
            if scan == "average":
                weight = np.sign(predicted_return)

            elif scan == "normal":
                if len(x) < 2 or x.std(ddof=1) == 0:
                    weight = 0.0
                else:
                    result = stats.ttest_1samp(
                        x,
                        popmean=0,
                        alternative="two-sided",
                    )
        
                    if not pd.isna(result.pvalue) and result.pvalue < alpha:
                        weight = np.sign(predicted_return)
                    else:
                        weight = 0.0
            elif scan == "non-parametric":
                # We can discuss whether this should be Wilcoxon,
                # sign test, or empirical-CDF against zero.
                
                x_nonzero = x[x != 0]
        
                if len(x_nonzero) < 2:
                    weight = 0.0
                else:
                    result = stats.wilcoxon(
                        x_nonzero,
                        alternative="two-sided",
                    )
        
                    if not pd.isna(result.pvalue) and result.pvalue < alpha:
                        weight = np.sign(predicted_return)
                    else:
                        weight = 0.0


            # alternative using empirical CDF
            """
            elif scan == "non-parametric":
        
                predicted_return, weight, pvalue = _empirical_zero_test(
                    x=x,
                    alpha=alpha,
                )
            """
             
            
            
            
            #The code below is incorrect statistically. We are supposed now to do t-test for the mean value to see if 
            #it is statisticaly different than zero. 
            '''
            elif scan == "normal":

                t_stat, pvalue = _normal_membership_test(
                    x,
                    0.0,
                    alternative="two-sided",
                )
            
                if not pd.isna(pvalue) and pvalue < alpha:
                    weight = np.sign(predicted_return)
                else:
                    weight = 0.0


            elif scan == "non-parametric":

                u, pvalue = _empirical_membership_test(
                    x=x,
                    y=0.0,
                    alternative="two-sided",
                )

                if not pd.isna(pvalue) and pvalue < alpha:
                    weight = np.sign(predicted_return)
                else:
                    weight = 0.0
            print ("the pvalue is", pvalue)
            '''
    
            return predicted_return, weight
    
        for T in valid_dates:
            prediction_date = T + pd.offsets.MonthEnd(1)
    
            if prediction_date not in predicted_factor_returns_df.index:
                continue
    
            T_minus_1 = T - pd.offsets.MonthEnd(1)

            #Removed
            '''if T_minus_1 not in valid_dates:
                continue
                '''
    
            for factor in self.factor_cols:
    
                #realized_return = ff6.loc[T_minus_1, factor]
                realized_return = ff6.loc[T, factor]
    
                if pd.isna(realized_return):
                    continue
    
                #p_opt = percentiles[0]

                
                for p in percentiles:
    
                    scan_returns = _selected_returns(
                        target_econ_date=T_minus_1,
                        percentile=p,
                        factor=factor,
                    )

    
                    if _scan_accepts(scan_returns, realized_return):
                        p_opt = p
                        break
                    p_opt=p
    
                optimal_percentile_df.loc[
                    T,
                    f"{factor}_p_opt",
                    ] = p_opt
                

                if predict == "regression":

                    predicted_return, model = one_factor_regression_prediction_at_T(
                        T=T,
                        factor=factor,
                        percentile=p_opt,
                        ff6_df=ff6_df,
                        economic_variables=economic_variables_df,
                        macro_df=macro_df,
                        regression_cols=regression_cols,
                        features_df=features_df,
                        distance_cols=distance_cols,
                        min_obs=min_obs,
                    )
                
                    if pd.isna(predicted_return):
                        weight = 0
                    elif predicted_return > 0:
                        weight = 1
                    elif predicted_return < 0:
                        weight = -1
                    else:
                        weight = 0

                else:
                    prediction_returns = _selected_returns(
                        target_econ_date=T,
                        percentile=p_opt,
                        factor=factor,
                    )
        
                    predicted_return, weight = _prediction_weight(
                        prediction_returns
                    )

                #debug
                '''if p_opt==100:
                    print("date processed",T)
                    print("p=100 scan returns",scan_returns)
                    print("p=100 scan returns average", scan_returns.mean())
                    print("The realized return for", T, "is", realized_return)
                    print("prediction returns dataframe", prediction_returns)
                    print("predicted return", predicted_return)'''
                    
                    
                
    
                predicted_factor_returns_df.loc[
                    prediction_date,
                    factor,
                ] = predicted_return
    
                weights_df.loc[
                    #prediction_date,
                    T,
                    factor,
                ] = weight
                
                weights_with_percentiles_df = pd.concat(
                    [weights_df, optimal_percentile_df],
                    axis=1,
                )
    
        return weights_with_percentiles_df, predicted_factor_returns_df
    

def compute_simple_factor_timing(
    ff6_df,
    economic_variables_df,
    start_date,
    percentile=20,
    factor_cols=None,
    distance_metric="euclidean",
    exclusion_months=36,
):
    """
    Functional wrapper around ``FactorTimingWeights.simple``.
    """
    model = FactorTimingWeights(
        ff6_df=ff6_df,
        economic_variables_df=economic_variables_df,
        factor_cols=factor_cols,
    )
    
    return model.simple(
        start_date=start_date,
        percentile=percentile,
        distance_metric=distance_metric,
        exclusion_months=exclusion_months,
    )

    
def _run_optimal_percentile_one_factor(
    factor,
    ff6_df,
    economic_variables_df,
    kwargs,
):
    """
    Run the exact notebook optimal-percentile method for one factor.
    """
    model = FactorTimingWeights(
        ff6_df=ff6_df,
        economic_variables_df=economic_variables_df,
        factor_cols=[factor],
    )

    weights_one_df, predicted_one_df = model.optimal_percentile(
        factor_cols=[factor],
        **kwargs,
    )

    return factor, weights_one_df, predicted_one_df


def compute_optimal_percentile_timing(
    ff6_df,
    economic_variables_df,
    start_date,
    alpha=0.05,
    factor_cols=None,
    scan="average",
    predict="average",
    percentile_start=10,
    percentile_step=5,
    exclusion_months=36,
    macro_df=None,
    regression_cols=None,
    features_df=None,
    distance_cols=None,
    min_obs=None,
    distance_metric="euclidean",
    n_jobs=1,
    verbose=0,
    backend="loky",
):
    """
    Run adaptive optimal-percentile timing, optionally in parallel by factor.

    Parameters
    ----------
    exclusion_months : int, default 36
        Exclude the most recent months before T from percentile selection.
    n_jobs : int, default 1
        ``1`` runs sequentially. Positive values or ``-1`` use joblib.
    verbose : int, default 0
        Joblib progress level.
    backend : str, default "loky"
        Joblib backend.

    Returns
    -------
    weights_with_percentiles_df, predicted_factor_returns_df
        Combined outputs in the same column order as ``factor_cols``.

    Notes
    -----
    Parallelization is only across factors. Each factor's monthly walk-forward
    sequence remains serial and therefore preserves the notebook timing logic.
    """
    if factor_cols is None:
        factor_cols = list(FactorTimingWeights.DEFAULT_FACTORS)

    factor_cols = list(factor_cols)


    kwargs = {
        "start_date": start_date,
        "alpha": alpha,
        "scan": scan,
        "predict": predict,
        "percentile_start": percentile_start,
        "percentile_step": percentile_step,
        "exclusion_months": exclusion_months,
        "macro_df": macro_df,
        "regression_cols": regression_cols,
        "features_df": features_df,
        "distance_cols": distance_cols,
        "min_obs": min_obs,
        "distance_metric": distance_metric,
    }

    if n_jobs == 1:
        results = [
            _run_optimal_percentile_one_factor(
                factor,
                ff6_df,
                economic_variables_df,
                kwargs,
            )
            for factor in factor_cols
        ]
    else:
        try:
            from joblib import Parallel, delayed
        except ImportError as error:
            raise ImportError(
                "Parallel execution requires joblib. "
                "Install joblib or use n_jobs=1."
            ) from error

        results = Parallel(
            n_jobs=n_jobs,
            backend=backend,
            verbose=verbose,
        )(
            delayed(_run_optimal_percentile_one_factor)(
                factor,
                ff6_df,
                economic_variables_df,
                kwargs,
            )
            for factor in factor_cols
        )

    weights_parts = []
    predicted_parts = []

    for factor, weights_one_df, predicted_one_df in results:
        expected_weight_columns = [
            factor,
            f"{factor}_p_opt",
        ]
        available_weight_columns = [
            column
            for column in expected_weight_columns
            if column in weights_one_df.columns
        ]
        weights_parts.append(
            weights_one_df[available_weight_columns]
        )
        predicted_parts.append(
            predicted_one_df[[factor]]
        )

    weights_with_percentiles_df = pd.concat(
        weights_parts,
        axis=1,
    ).sort_index()

    predicted_factor_returns_df = pd.concat(
        predicted_parts,
        axis=1,
    ).sort_index()

    ordered_weight_columns = [
        *factor_cols,
        *[f"{factor}_p_opt" for factor in factor_cols],
    ]
    ordered_weight_columns = [
        column
        for column in ordered_weight_columns
        if column in weights_with_percentiles_df.columns
    ]

    weights_with_percentiles_df = (
        weights_with_percentiles_df[ordered_weight_columns]
    )
    predicted_factor_returns_df = (
        predicted_factor_returns_df[factor_cols]
    )

    return (
        weights_with_percentiles_df,
        predicted_factor_returns_df,
    )
