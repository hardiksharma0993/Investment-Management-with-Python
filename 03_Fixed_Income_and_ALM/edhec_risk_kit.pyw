import pandas as pd
import numpy as np
from scipy.optimize import minimize
import ipywidgets as widgets
from IPython.display import display

def drawdown(return_series: pd.Series):
    """Takes a time series of asset returns
    Computes and returns a DataFrame that contains:
    the wealth index
    the previous peaks
    percent drawdowns
    """
    wealth_index = 1000*(1+return_series).cumprod()
    previous_peaks = wealth_index.cummax()
    drawdowns = (wealth_index - previous_peaks)/previous_peaks
    return pd.DataFrame({
        "Wealth": wealth_index,
        "Peaks": previous_peaks,
        "Drawdown": drawdowns})


def get_ffme_returns():
    """
    Load the Fama-French Dataset for the returns of the Top and Bottom Deciles by MarketCap
    """
    me_m = pd.read_csv("Portfolios_Formed_on_ME_monthly_EW.csv",
                       header=0, index_col=0, na_values=-99.99)
    rets = me_m[['Lo 10', 'Hi 10']]
    rets.columns = ['SmallCap', 'LargeCap']
    rets = rets / 100
    rets.index = pd.to_datetime(rets.index, format="%Y%m").to_period('M')
    return rets

def get_hfi_returns():
    """
    Load and format the EDHEC Hedge Fund Index Returns
    """
    hfi = pd.read_csv("edhec-hedgefundindices.csv",
                      header=0, index_col=0, parse_dates=True)
    hfi = hfi/100
    hfi.index = hfi.index.to_period('M')
    return hfi

def get_ind_returns():
    """
    """
    ind = pd.read_csv("ind30_m_ew_rets.csv", header=0, index_col=0, parse_dates=True)/100
    ind.index = pd.to_datetime(ind.index, format='%Y%m').to_period('M')
    ind.columns = ind.columns.str.strip()
    return ind


def get_ind_size():
    """
    """
    ind = pd.read_csv("ind30_m_size.csv", header=0, index_col=0, parse_dates=True)
    ind.index = pd.to_datetime(ind.index, format='%Y%m').to_period('M')
    ind.columns = ind.columns.str.strip()
    return ind

def get_ind_nfirms():
    """
    """
    ind = pd.read_csv("ind30_m_nfirms.csv", header=0, index_col=0, parse_dates=True)
    ind.index = pd.to_datetime(ind.index, format='%Y%m').to_period('M')
    ind.columns = ind.columns.str.strip()
    return ind

def get_total_market_index_returns():
    """
    Calculates the total market-cap-weighted index returns
    across all 30 industries.
    """

    ind_returns = get_ind_returns()
    ind_nfirms = get_ind_nfirms()
    ind_size = get_ind_size()

    # Calculate market capitalisation of each industry
    ind_mktcap = ind_nfirms * ind_size

    # Calculate total market capitalisation
    total_mktcap = ind_mktcap.sum(axis="columns")

    # Calculate industry market-cap weights
    ind_capweight = ind_mktcap.divide(total_mktcap, axis="rows")

    # Calculate total market returns
    total_market_return = (ind_capweight * ind_returns).sum(axis="columns")

    return total_market_return


def skewness(r):
    """
    Alternative to scipy.stats.skew()
    Computes the skewness of the supplied Series or DataFrame
    Returns a float or a Series
    """
    demeaned_r = r-r.mean()
    # use the population standard deviation, so set dof = 0
    sigma_r = r.std(ddof=0)
    exp = (demeaned_r**3).mean()
    return exp/sigma_r**3

def semideviation(r):
    """
    Returns the semideviation aka negative semideviation of r
    r must be a Series or a DataFrame
    """
    is_negative = r < 0
    return r[is_negative].std(ddof=0)
    
def kurtosis(r):
    """
    Alternative to scipy.stats.kurtosis()
    Computes the kurtosis of the supplied Series or DataFrame
    Returns a float or a Series
    """
    demeaned_r = r-r.mean()
    # use the population standard deviation, so set dof = 0
    sigma_r = r.std(ddof=0)
    exp = (demeaned_r**4).mean()
    return exp/sigma_r**4

import scipy.stats
def is_normal(r, level=0.01):
    """
    Applied the Jarque-Bera test to determine if a Series is normal or not
    Test is applied at 1% level by default
    Returns True if the hypothesis of normality is accepted, False otherwise
    """
    statistic, p_value = scipy.stats.jarque_bera(r)
    return p_value > level


def var_historic(r, level=5):
    """
    VaR Historic
    """
    if isinstance(r, pd.DataFrame):
        return r.aggregate(var_historic, level=level)
    elif isinstance(r, pd.Series):
        return -np.percentile(r, level)
    else:
        raise TypeError("Expected r to be Series or DataFrame")
        
from scipy.stats import norm
def var_gaussian(r, level=5, modified=False):
    """
    Returns the parametric Gaussian VaR of a Series or DataFrame
    """
    # Compute the Z score assuming it was Guassian
    z = norm.ppf(level/100)
    return -(r.mean() + z*r.std(ddof=0))


from scipy.stats import norm
def var_guassian(r, level=5, modified=False):
    """
    Returns the parametric Gaussian VaR of a Series or DataFrame
    If "modified" is True, then the modified VaR is returned,
    using the Cornish-Fisher modification
    """
    # Compute the Z score assuming it was Guassian
    z = norm.ppf(level/100)
    if modified:
        #modify the Z score based on observed skewness and kurtosis
        s = skewness(r)
        k = kurtosis(r)
        z = (z + 
                (z**2 - 1)*s/6 +
                (z**3 -3*z)*(k-3)/24 -
                (2*z**3 - 5*z)*(s**2)/36
            )
    
    return -(r.mean() + z*r.std(ddof=0))


def cvar_historic(r, level=5):
    """
    Computes Conditional VaR of Series or DataFrame
    """
    if isinstance(r, pd.Series):
        is_beyond = r <= -var_historic(r, level=level)
        return -r[is_beyond].mean()
    elif isinstance(r, pd.DataFrame):
        return r.aggregate(cvar_historic, level=level)
    else:
        raise TypeError("Expected r to be a Series or DataFrame")
        
def annualize_rets(r, periods_per_year):
    """
    Annualizes a set of returns.
    """
    compounded_growth = (1 + r).prod()
    n_periods = r.shape[0]
    return compounded_growth**(periods_per_year / n_periods) - 1


def annualize_vol(r, periods_per_year):
    """
    Annualizes the volatility of a set of returns.
    """
    return r.std() * (periods_per_year ** 0.5)


def sharpe_ratio(r, riskfree_rate, periods_per_year):
    """
    Computes the annualized Sharpe ratio of a set of returns.
    """

    # Convert annual risk-free rate to per-period rate
    rf_per_period = (1 + riskfree_rate)**(1 / periods_per_year) - 1

    # Calculate excess returns
    excess_ret = r - rf_per_period

    # Annualize excess returns and volatility
    ann_ex_ret = annualize_rets(excess_ret, periods_per_year)
    ann_vol = annualize_vol(r, periods_per_year)

    return ann_ex_ret / ann_vol


def portfolio_return(weights, returns):
    """
    Weights -> Returns
    """
    return weights.T @ returns

def portfolio_vol (weights, covmat):
    """
    Weights -> Vol 
    """
    return (weights.T @ covmat @ weights)**0.5 


def plot_ef2(n_points, er, cov, style=".-"):
    """
    Plots the 2-asset efficient frontier
    """
    if er.shape[0] != 2 or er.shape[0] != 2:
        raise ValueError ("plot_ef2 can only plot 2-asset frontiers")
    weights = [np.array([w, 1-w]) for w in np.linspace(0, 1, n_points)]
    rets = [portfolio_return(w, er) for w in weights]
    vols = [portfolio_vol(w, cov) for w in weights]
    ef = pd.DataFrame({"Returns": rets, "Volatility": vols})
    
    return ef.plot.line(x="Volatility", y = "Returns", style=style)

# min portfolio vol optimizer:
from scipy.optimize import minimize
def minimize_vol(target_return, er, cov):
    """
    target_ret --> Weight 
    """
    n = er.shape[0]
    init_guess = np.repeat(1/n, n)
    bounds = ((0.0, 1),)*n
    return_is_target = {
        'type': 'eq',
        'args': (er,),
        'fun': lambda weights, er: target_return - portfolio_return(weights, er)
    }
    weights_sum_to_1 = {
        'type': 'eq',
        'fun': lambda weights: np.sum(weights) - 1   
    }
    results = minimize(portfolio_vol, init_guess,
                       args=(cov,), method="SLSQP",
                       options={'disp': False},
                       constraints=(return_is_target, weights_sum_to_1),
                       bounds=bounds
                      )
    return results.x

import scipy.optimize as opt

def optimal_weights(n_points, er, cov):
    """
    ->generates a list of weights to run the optimizer on to minimize the vol  
    """
    target_rs = np.linspace(er.min(), er.max(), n_points)
    weights = [minimize_vol(target_return, er, cov) for target_return in target_rs]
    return weights



def msr(riskfree_rate, er, cov):
    """
    Returns the weights of the portfolio that gives
    the maximum Sharpe ratio.
    """

    n = er.shape[0]
    init_guess = np.repeat(1/n, n)
    bounds = ((0.0, 1.0),) * n

    weights_sum_to_1 = {
        'type': 'eq',
        'fun': lambda weights: np.sum(weights) - 1
    }

    def neg_sharpe_ratio(weights, riskfree_rate, er, cov):
        r = portfolio_return(weights, er)
        vol = portfolio_vol(weights, cov)
        return -(r - riskfree_rate) / vol

    results = minimize(
        neg_sharpe_ratio,
        init_guess,
        args=(riskfree_rate, er, cov),
        method="SLSQP",
        options={'disp': False},
        constraints=(weights_sum_to_1,),
        bounds=bounds
    )

    return results.x


def gmv(cov):
    """
    Returns the weights of the Global minimum Vol portfolio
    given the covariance matrix
    """
    n = cov.shape[0]
    return msr(0, np.repeat(1,n), cov)

def plot_ef(n_points, er, cov, show_cml=False, style='.-', riskfree_rate=0, show_ew=False, show_gmv=False):
    """
    Plots the multi-asset efficient frontier
    """
    weights = optimal_weights(n_points, er, cov)
    rets = [portfolio_return(w, er) for w in weights]
    vols = [portfolio_vol(w, cov) for w in weights]
    ef = pd.DataFrame({
        "Returns": rets,
        "Volatility": vols
    })
    ax = ef.plot.line(x="Volatility", y="Returns", style=style)
    if show_ew:  
        n = er.shape[0]
        w_ew = np.repeat(1/n, n)
        r_ew = portfolio_return(w_ew, er)
        vol_ew = portfolio_vol(w_ew, cov)
        # Display EW (equally weighted portfolio)
        ax.plot([vol_ew], [r_ew], color="goldenrod", marker="o", markersize=12)
    if show_gmv:  
        w_gmv = msr(0, np.repeat(1/n, n), cov)
        r_gmv = portfolio_return(w_gmv, er)
        vol_gmv = portfolio_vol(w_gmv, cov)
        # Display GMV (Global Minimum Variance portfolio)
        ax.plot([vol_gmv], [r_gmv], color="midnightblue", marker="o", markersize=12)   
    if show_cml:
        ax.set_xlim(left=0)
        # Find the optimal portfolio (Maximum Sharpe Ratio)
        w_msr = msr(riskfree_rate, er, cov)
        # Calculate its return and volatility
        r_msr = portfolio_return(w_msr, er)
        vol_msr = portfolio_vol(w_msr, cov)

        # Add CML(Capital Market Line)
        ##now in CML, the x point = 0 as risk free rate has 0 volatility and y point is the volatiity of the msr(i.e,m max sharpe ratio portfolio)
        cml_x = [0, vol_msr]
        ##in CML, the x point = rf as risk free rate (as when vol is 0, the returns - rf) and y point is the return when the volatiity is vol_msr, i.e., then return is returns of msr portfolio i.e., r_msr
        cml_y = [riskfree_rate, r_msr]

        ax.plot(cml_x, cml_y, color="green",
                marker="o", linestyle="dashed", markersize=12, linewidth=2)
        return ax
    


def run_cppi(risky_r, safe_r=None, m=3, start=1000, floor=0.8, riskfree_rate=0.03, drawdown=None):
    """
    Run a backtest of the CPPI strategy, given a set of returns for the risky asset.
    Returns a dictionary containing: Asset Value History, Risk Budget(i.e.,cushion) History,
    Risky Weight History.
    """

    # set up the CPPI parameters
    dates = risky_r.index
    n_steps = len(dates)
    account_value = start
    floor_value = start * floor
    peak = start

    if isinstance(risky_r, pd.Series):
        risky_r = pd.DataFrame(risky_r, columns=["R"])

    if safe_r is None:
        safe_r = pd.DataFrame().reindex_like(risky_r)
        safe_r.iloc[:, :] = riskfree_rate / 12  # fast way to set all values to a number--> "safe_r.iloc[:, :]" assigns the risk-free rate to every cell using Pandas indexing rather than directly modifying the underlying NumPy array.

    # set up some DataFrames for saving intermediate values
    account_history = pd.DataFrame().reindex_like(risky_r)
    risky_w_history = pd.DataFrame().reindex_like(risky_r)
    cushion_history = pd.DataFrame().reindex_like(risky_r)

    for step in range(n_steps):    #running forloop here
        if drawdown is not None: 
            peak = np.maximum(peak, account_value)     #here peak refers to previous peak, so its maximum of peak we have seen so far or account_value (i.e,account_value as per CPPI) 
            floor_value = peak*(1-drawdown)           #if we have a drawdown constrain in our CPPI strategy, that means our floor value will change to dynamically adjust as the peak changes.  
        cushion = (account_value - floor_value)/account_value
        risky_w = m*cushion        #weight allocated to risky asset
        #constraints:dont go allocation >100% and dont go below 0%
        risky_w = np.minimum(risky_w, 1)          #we need to make sure that weight allocated to risky assets do not exceed 100% i.e, 1 as if risky_w come out to be >100%, we want to limit upto 100% as we don't want to take leverag/borrowing.
        risky_w = np.maximum(risky_w, 0)          #we want to make sure that weight allocated to risky assets is a positive number

        safe_w = 1-risky_w         #weight allocated to safe asset
        risky_alloc = account_value*risky_w
        safe_alloc = account_value*safe_w
        #update the account_value for this time step
        account_value = risky_alloc*(1+risky_r.iloc[step]) + safe_alloc*(1+safe_r.iloc[step])                  #here step means that timestep i.e, at that point in time and then it will continue running that loop for every timestep
        #save the values so that I can look at the history and plot it etc
        cushion_history.iloc[step] = cushion
        risky_w_history.iloc[step] = risky_w
        account_history.iloc[step] = account_value
    risky_wealth = start*(1+risky_r).cumprod()
    backtest_result = {                                  #creating a dictionary      
        "Wealth": account_history,
        "Risky Wealth": risky_wealth,
        "Risk Budget": cushion_history,
        "Risky Allocation": risky_w_history,
        "m": m,
        "start": start,
        "floor": floor,
        "risky_r": risky_r,
        "safe_r": safe_r
    }
    return backtest_result


def summary_stats(r, riskfree_rate=0.03):
    """
    Return a DataFrame that contains aggregated summary stats for the returns
    in the columns of r
    """
    ann_r = r.aggregate(annualize_rets, periods_per_year=12)
    ann_vol = r.aggregate(annualize_vol, periods_per_year=12)
    ann_sr = r.aggregate(sharpe_ratio, riskfree_rate=riskfree_rate, periods_per_year=12)
    dd = r.aggregate(lambda r: drawdown(r).Drawdown.min())
    skew = r.aggregate(skewness)
    kurt = r.aggregate(kurtosis)
    cf_var5 = r.aggregate(var_gaussian, modified=True)
    hist_cvar5 = r.aggregate(cvar_historic)

    return pd.DataFrame({
        "Annualized Return": ann_r,
        "Annualized Vol": ann_vol,
        "Skewness": skew,
        "Kurtosis": kurt,
        "Cornish-Fisher VaR (5%)": cf_var5,
        "Historic CVaR (5%)": hist_cvar5,
        "Sharpe Ratio": ann_sr,
        "Max Drawdown": dd
    })

def gbm0(n_years=10, n_scenarios=1000, mu=0.07, sigma=0.15, steps_per_year=12, s_0=100.0):      #gbm is geometric brownian motion, s_0 is initil stock price
    """
    Evolution of a Stock Price using a Geometric Brownian Motion Model
    """
    dt = 1/steps_per_year                  #dt is delta time i.e., amount by which we should change the time as i am generating the stock price.
    n_steps = int(n_years*steps_per_year)  #n_Steps indicates how many times we want to do this.
    xi = np.random.normal(size=(n_steps, n_scenarios))  # \xi is the rondom normal number of the brownian motion. Numpy(np) can generate random no.'s of their model support for random returns. so n_steps will be rows here is the new stock price, n_scenarios will be columns for every new scneario
    rets = mu*dt + sigma*np.sqrt(dt)*xi
    rets = pd.DataFrame(rets)
    #now we are converting rets to prices
    prices = s_0*(1+rets).cumprod()   #cumprod() helps transform a series of periodic returns into a simulated stock-price path.
    return prices

#gbm1 below will do exact same thing that gbm0 was doing above, but its just that its doing less loops. It's just a way of making the code a lot more efficient.
def gbm1(n_years=10, n_scenarios=1000, mu=0.07, sigma=0.15, steps_per_year=12, s_0=100.0):      #gbm is geometric brownian motion, s_0 is initil stock price
    """
    Evolution of a Stock Price using a Geometric Brownian Motion Model
    """
    dt = 1/steps_per_year                  #dt is delta time i.e., amount by which we should change the time as i am generating the stock price.
    n_steps = int(n_years*steps_per_year)  #n_Steps indicates how many times we want to do this.
    rets_plus_1 = np.random.normal(loc=(1+mu*dt),scale=(sigma*np.sqrt(dt)), size=(n_steps, n_scenarios))  # \xi is the rondom normal number of the brownian motion. Numpy(np) can generate random no.'s of their model support for random returns. so n_steps will be rows here is the new stock price, n_scenarios will be columns for every new scneario
    #now we are converting rets to prices
    prices = s_0*pd.DataFrame(rets_plus_1).cumprod()   #cumprod() helps transform a series of periodic returns into a simulated stock-price path.
    return prices

def gbm(n_years=10, n_scenarios=1000, mu=0.07, sigma=0.15, steps_per_year=12, s_0=100.0):      #gbm is geometric brownian motion, s_0 is initil stock price
    """
    Evolution of a Stock Price using a Geometric Brownian Motion Model
    """
    dt = 1/steps_per_year                  #dt is delta time i.e., amount by which we should change the time as i am generating the stock price.
    n_steps = int(n_years*steps_per_year)  #n_Steps indicates how many times we want to do this.
    rets_plus_1 = np.random.normal(loc=(1+mu*dt),scale=(sigma*np.sqrt(dt)), size=(n_steps, n_scenarios))  # \xi is the rondom normal number of the brownian motion. Numpy(np) can generate random no.'s of their model support for random returns. so n_steps will be rows here is the new stock price, n_scenarios will be columns for every new scneario.
    rets_plus_1[0] = 1
    #now we are converting rets to prices
    prices = s_0*pd.DataFrame(rets_plus_1).cumprod()   #cumprod() helps transform a series of periodic returns into a simulated stock-price path.
    return prices

# Convert annual effective rate to continuously compounded rate
def ann_to_inst(r):
    return np.log(1 + r)


# Convert continuously compounded rate to annual effective rate
def inst_to_ann(r):
    return np.exp(r) - 1
    
# 4. Define the Cox-Ingersoll-Ross (CIR) model

def cir(n_years=10, n_scenarios=1, a=0.05, b=0.03,
        sigma=0.05, steps_per_year=12, r_0=None):
    """
    Implements the Cox-Ingersoll-Ross (CIR) interest rate model
    and calculates zero-coupon bond prices.
    """

    if r_0 is None:
        r_0 = b

    # Convert annual rate to continuously compounded rate
    r_0 = ann_to_inst(r_0)

    dt = 1 / steps_per_year
    num_steps = int(n_years * steps_per_year) + 1

    # Generate random shocks
    shock = np.random.normal(
        0,
        scale=np.sqrt(dt),
        size=(num_steps, n_scenarios)
    )

    # Store simulated interest rates
    rates = np.empty_like(shock)
    rates[0] = r_0

    # Bond pricing parameters
    h = np.sqrt(a**2 + 2 * sigma**2)
    zc_prices = np.empty_like(shock)

    # Zero-coupon bond pricing function
    def price(ttm, r):
        _A = (
            (2 * h * np.exp((h + a) * ttm / 2))
            / (2 * h + (h + a) * (np.exp(h * ttm) - 1))
        ) ** (2 * a * b / sigma**2)

        _B = (
            2 * (np.exp(h * ttm) - 1)
            / (2 * h + (h + a) * (np.exp(h * ttm) - 1))
        )

        return _A * np.exp(-_B * r)

    # Initial zero-coupon bond price
    zc_prices[0] = price(n_years, r_0)

    # Simulate interest rates and bond prices
    for step in range(1, num_steps):
        r_t = rates[step - 1]

        d_r_t = (
            a * (b - r_t) * dt
            + sigma * np.sqrt(r_t) * shock[step]
        )

        rates[step] = abs(r_t + d_r_t)

        # Bond price based on remaining maturity
        zc_prices[step] = price(
            n_years - step * dt,
            rates[step]
        )

    # Convert simulated rates back to annual effective rates
    rates = pd.DataFrame(
        data=inst_to_ann(rates),
        index=range(num_steps)
    )

    zc_prices = pd.DataFrame(
        data=zc_prices,
        index=range(num_steps)
    )

    return rates, zc_prices

    
##Present Value of Liabilities and Funding Ratio
def discount(t, r):
    """
    Compute the price of a pure discount bond that pays a dollar at time period t
    and r is the per-period interest rate
    returns a |t| x |r| Series or DataFrame
    r can be a float, Series or DataFrame
    returns a DataFrame indexed by t
    """

    discounts = pd.DataFrame([(r+1)**-i for i in t])                 #i in t part tells Python to repeat this calculation for every time period in t
    discounts.index = t                                              #Assigns the time periods as row labels in the resulting DataFrame
    return discounts       

def pv(flows, r):
    """
    Compute the present value of a sequence of cash flows given by the time (as an index) and amounts
    r can be a scalar, or a Series or DataFrame with the number of rows matching the num of rows in flows
    """
    dates = flows.index
    discounts = discount(dates, r)
    return discounts.multiply(flows, axis='rows').sum()         #Multiplies each cash flow by its corresponding discount factor and then add them all together.

def funding_ratio(assets, liabilities, r):
    """
    Computes the funding ratio of some assets given liabilites and interest rates
    """
    return pv(assets, r)/pv(liabilities, r)

# Funding Ratio Interactive Widget

def show_funding_ratio_widget(liabilities):

    assets_slider = widgets.IntSlider(
        min=1, max=10, step=1, value=5,
        description='Assets',
        continuous_update=True
    )

    r_slider = widgets.FloatSlider(
        min=0, max=0.20, step=0.01, value=0.10,
        description='Rate',
        continuous_update=True
    )

    result = widgets.HTML()

    def update(change=None):
        # Calculate funding ratio using current slider values
        fr = funding_ratio(
            assets_slider.value,
            liabilities,
            r_slider.value
        )

        # Display the selected inputs and calculated ratio
        result.value = (
            f"<b>Assets:</b> {assets_slider.value} &nbsp;&nbsp;"
            f"<b>Rate:</b> {r_slider.value:.2f} &nbsp;&nbsp;"
            f"<b>Funding ratio:</b> {fr*100:.2f}%"
        )

    # Update the result whenever either slider changes
    assets_slider.observe(update, names='value')
    r_slider.observe(update, names='value')

    # Display the initial funding ratio
    update()

    display(widgets.VBox([assets_slider, r_slider, result]))


def bond_cash_flows(maturity, principal=100, coupon_rate=0.03, coupons_per_year=12):
    """
    Returns a series of cash flows generated by a bond,
    indexed by a coupon number
    """

    n_coupons = round(maturity * coupons_per_year)
    coupon_amt = principal * coupon_rate / coupons_per_year
    coupon_times = np.arange(1, n_coupons + 1)
    cash_flows = pd.Series(data=coupon_amt, index=coupon_times)
    cash_flows.iloc[-1] += principal       #It means that for the last cash flow, also add in the princicpal because bond will also pay principal at maturity
    return cash_flows

def bond_price(maturity, principal=100, coupon_rate=0.03, coupons_per_year=12, discount_rate=0.03):
    """
    Computes the price of a bond that pays regular coupons until maturity
    at which time the principal and the final coupon is returned.
    This is not designed to be efficient, rather,
    it is to illustrate the underlying principle behind bond pricing!
    If discount_rate is a DataFrame, then this is assumed to be the rate on each coupon date
    and the bond value is computed over time.
    i.e. The index of the discount_rate DataFrame is assumed to be the coupon number
    """
    if isinstance(discount_rate, pd.DataFrame):
        pricing_dates = discount_rate.index
        prices = pd.DataFrame(index=pricing_dates, columns=discount_rate.columns)

        for t in pricing_dates:
            prices.loc[t] = bond_price(
                maturity - t / coupons_per_year,
                principal,
                coupon_rate,
                coupons_per_year,
                discount_rate.loc[t]
            )
        return prices
    else:  # base case ... single time period
        if maturity <= 0:
            return principal + principal * coupon_rate / coupons_per_year

        cash_flows = bond_cash_flows(
            maturity, principal, coupon_rate, coupons_per_year
        )
        return pv(cash_flows, discount_rate / coupons_per_year)

def macaulay_duration(flows, discount_rate):
    """
    Computes the Macaulay Duration of a sequence of cash flows
    """
    discounted_flows = discount(flows.index, discount_rate)*flows
    weights = discounted_flows/discounted_flows.sum()
    return np.average(flows.index, weights=weights)       # this numpy function will calculate the wieghted average.

def match_durations(cf_t, cf_s, cf_l, discount_rate):           #cf_t is cash flow of target, cf_s is cash flow of the short/lesser duration bond, cf_l is                                                                     cash flow of the longer duration bond
    """
    Returns the weight W in cf_s that, along with (1-W) in cf_l, will have an effective
    duration that matches cf_t.
    """
    d_t = macaulay_duration(cf_t, discount_rate)
    d_s = macaulay_duration(cf_s, discount_rate)
    d_l = macaulay_duration(cf_l, discount_rate)

    return (d_l - d_t) / (d_l - d_s)

def bond_total_return(monthly_prices, principal, coupon_rate, coupons_per_year):
    """
    Computes the total return of a Bond based on monthly bond prices and coupon payments.
    Assumes that coupons are paid at the end of the period
    and that coupons are reinvested in the bond.
    """

    coupons = pd.DataFrame(
        data=0.0,  # Changed from 0 to 0.0
        index=monthly_prices.index,
        columns=monthly_prices.columns
    )

    t_max = monthly_prices.index.max()

    pay_date = np.linspace(
        12 / coupons_per_year,
        t_max,
        int(coupons_per_year * t_max / 12),
        dtype=int
    )

    coupons.iloc[pay_date] = principal * coupon_rate / coupons_per_year

    total_returns = (monthly_prices + coupons) / monthly_prices.shift() - 1

    return total_returns.dropna()

def bt_mix(r1, r2, allocator, **kwargs):
    """
    Runs a back test (simulation) of allocating between two sets of returns.
    r1 and r2 are T x N DataFrames of returns where T is the time step index
    and N is the number of scenarios.
    allocator is a function that takes two sets of returns and allocator-specific
    parameters, and produces an allocation to the first portfolio (the rest of
    the money is invested in the GHP) as a T x 1 DataFrame.
    Returns a T x N DataFrame of the resulting N portfolio scenarios.
    """

    # Check whether both return DataFrames have the same dimensions
    if not r1.shape == r2.shape:
        raise ValueError("r1 and r2 need to be the same shape")

    # Call the allocator function to calculate the weight invested in portfolio 1
    weights = allocator(r1, r2, **kwargs)

    # Check whether the weights have the same dimensions as the return DataFrames
    if not weights.shape == r1.shape:
        raise ValueError("Allocator returned weights that don't match r1")

    # Calculate the combined portfolio return using the allocated weights
    # (1 - weights) represents the allocation to portfolio 2
    r_mix = weights * r1 + (1 - weights) * r2

    # Return the combined portfolio returns
    return r_mix

def fixedmix_allocator(r1, r2, w1, **kwargs):
    """
    Produces a time series over T steps of allocations between the PSP and GHP across N scenarios.
    PSP and GHP are T x N DataFrames that represent the returns of the PSP and GHP such that:
    each column is a scenario
    each row is the price for a timestep
    Returns an T x N DataFrame of PSP (performance seeking portfolio) Weights
    """
    return pd.DataFrame(data=w1, index=r1.index, columns=r1.columns)

def terminal_values(rets):
    """
    Returns the final values of a dollar at the end of the return period for each scenario
    """
    return (rets+1).prod()               #its simply compounded return. Its final values of a dollar

def terminal_stats(rets, floor=0.8, cap=np.inf, name="Stats"):
    """
    Produce Summary Statistics on the terminal values per invested dollar
    across a range of N scenarios
    rets is a T x N DataFrame of returns, where T is the time-step (we assume rets is sorted by time)
    Returns a 1 column DataFrame of Summary Stats indexed by the stat name
    """
    terminal_wealth = (rets + 1).prod()
    breach = terminal_wealth < floor
    reach = terminal_wealth >= cap

    p_breach = breach.mean() if breach.sum() > 0 else np.nan
    p_reach = reach.mean() if reach.sum() > 0 else np.nan          # fixed: was breach.mean()
    e_short = (floor - terminal_wealth[breach]).mean() if breach.sum() > 0 else np.nan
    e_surplus = (terminal_wealth[reach] - cap).mean() if reach.sum() > 0 else np.nan  # fixed: sign

    sum_stats = pd.DataFrame.from_dict({
        "mean": terminal_wealth.mean(),
        "std": terminal_wealth.std(),
        "p_breach": p_breach,
        "e_short": e_short,
        "p_reach": p_reach,
        "e_surplus": e_surplus
    }, orient="index", columns=[name])

    return sum_stats

def glide_path_allocator(r1, r2, start_glide=1, end_glide=0):
    """
    Simulates a Target-Date-Fund style gradual move from r1 to r2.
    Returns the % of the portfolio allocated to r1 at each time step (the rest goes to r2).
    """
    n_points = r1.shape[0]   # number of time steps (rows)
    n_col = r1.shape[1]      # number of scenarios (columns)

    # % allocated to r1 over time, falling in a straight line from start_glide to end_glide
    path = pd.Series(data=np.linspace(start_glide, end_glide, num=n_points))

    # same allocation path repeated for every scenario
    paths = pd.concat([path] * n_col, axis=1)

    paths.index = r1.index
    paths.columns = r1.columns
    return paths   # allocation to r1; bt_mix uses it to blend r1 and r2


# Description:
# Dynamic CPPI-style allocator that splits a portfolio between a risky asset (PSP) and a safe asset (GHP).
# At every time step it discounts the floor to today's value using zero-coupon bond prices (we are using ZC bond as proxy for duration matched portfolio)
# then invests m x cushion (account value above that floor value) in the PSP, capped between 0% and 100%.
# As the account falls toward the floor, money shifts to the GHP; as it rises, more goes to the PSP.
# Returns a DataFrame (time steps x scenarios) of the weights held in the PSP at each step.
def floor_allocator(psp_r, ghp_r, floor, zc_prices, m=3):
    """
    Allocate between PSP and GHP with the goal to provide exposure to the upside
    of the PSP without going violating the floor.
    Uses a CPPI-style dynamic risk budgeting algorithm by investing a multiple
    of the cushion in the PSP
    Returns a DataFrame with the same shape as the psp/ghp representing the weights in the PSP
    """
    if zc_prices.shape != psp_r.shape:
        raise ValueError("PSP and ZC Prices must have the same shape")

    n_steps, n_scenarios = psp_r.shape
    account_value = np.repeat(1, n_scenarios)
    floor_value = np.repeat(1, n_scenarios)
    w_history = pd.DataFrame(index=psp_r.index, columns=psp_r.columns)

    for step in range(n_steps):           #it means for every single pt in time, we are going to run through a CPPI algorithm as below.
        floor_value = floor * zc_prices.iloc[step]   ## PV of Floor assuming today's rates and flat YC. The zero-coupon price tells you how much cash you need today to guarantee the floor later. Everything above that cash is the cushion you are free to risk. This steps gives discounted value of the floor
        cushion = (account_value - floor_value) / account_value
        psp_w = (m * cushion).clip(0, 1)             # same as applying min and max. .clip(0, 1) forces every value to stay between 0 and 1: anything below 0 becomes 0, anything above 1 becomes 1, and values already between them are left alone. It is needed because m * cushion can go above 1 when the cushion is large (e.g. 3 × 0.445 = 1.34) or below 0 when the account falls under the floor's present value. Neither is a valid weight for a portfolio with no leverage and no shorting.
        ghp_w = 1 - psp_w
        psp_alloc = account_value * psp_w
        ghp_alloc = account_value * ghp_w
        # recompute the new account value at the end of this step
        account_value = psp_alloc * (1 + psp_r.iloc[step]) + ghp_alloc * (1 + ghp_r.iloc[step])
        w_history.iloc[step] = psp_w
    return w_history

    

#Implements a dynamic portfolio allocation strategy based on CPPI and drawdown control.
#Maintains a floor at (1 - maxdd) of the portfolio's previous peak value.
#Calculates the cushion above this floor and allocates a multiple (m) of it to the risky portfolio (PSP), with the remainder invested in the safe portfolio (GHP).
#Recalculates portfolio value and its running peak after each period, dynamically adjusting allocations to limit drawdowns while retaining upside participation.
def drawdown_allocator(psp_r, ghp_r, maxdd, m=3):
    """
    Allocate between PSP and GHP with the goal to provide exposure to the upside
    of the PSP without going violating the floor.
    Uses a CPPI-style dynamic risk budgeting algorithm by investing a multiple
    of the cushion in the PSP
    Returns a DataFrame with the same shape as the psp/ghp representing the weights in the PSP
    """
    n_steps, n_scenarios = psp_r.shape
    account_value = np.repeat(1, n_scenarios)
    floor_value = np.repeat(1, n_scenarios)
    peak_value = np.repeat(1, n_scenarios)
    w_history = pd.DataFrame(index=psp_r.index, columns=psp_r.columns)

    for step in range(n_steps):
        floor_value = (1-maxdd)*peak_value  ### Floor is based on Prev Peak. # Sets the protection floor at (1 - maxdd) of the portfolio's previous peak value, thereby limiting the permitted drawdown.
        cushion = (account_value - floor_value)/account_value
        psp_w = (m*cushion).clip(0, 1) # same as applying min and max
        ghp_w = 1-psp_w
        psp_alloc = account_value*psp_w
        ghp_alloc = account_value*ghp_w

        # recompute the new account value and prev peak at the end of this step
        account_value = psp_alloc*(1+psp_r.iloc[step]) + ghp_alloc*(1+ghp_r.iloc[step])
        peak_value = np.maximum(peak_value, account_value)
        w_history.iloc[step] = psp_w
    return w_history