import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm


def lognormal_cdf(x, mu, sigma):
    """
    CDF логнормального распределения.
    Если X ~ LogNormal(mu, sigma), то ln(X) ~ N(mu, sigma^2).
    """
    x = np.asarray(x, dtype=float)
    cdf = np.zeros_like(x, dtype=float)

    positive = x > 0
    cdf[~positive] = 0.0

    inf_mask = np.isinf(x)
    cdf[inf_mask] = 1.0

    regular = positive & (~inf_mask)
    cdf[regular] = norm.cdf((np.log(x[regular]) - mu) / sigma)

    return cdf


def interval_probabilities(mu, sigma, lower, upper):
    """
    Вероятности попадания в каждый интервал:
    P(lower_i <= X <= upper_i).
    """
    return lognormal_cdf(upper, mu, sigma) - lognormal_cdf(lower, mu, sigma)


def _objective(params, lower, upper, observed):
    """
    Целевая функция для оптимизации.

    params = [mu, log_sigma]
    sigma = exp(log_sigma), чтобы sigma всегда было > 0.

    Минимизируем сумму квадратов отклонений
    между наблюдаемыми и теоретическими долями.
    """
    mu, log_sigma = params
    sigma = np.exp(log_sigma)

    model_probs = interval_probabilities(mu, sigma, lower, upper)

    model_probs = np.clip(model_probs, 1e-12, 1.0)
    model_probs = model_probs / model_probs.sum()

    return np.sum((model_probs - observed) ** 2)


def fit_lognormal(lower, upper, shares_percent):
    """
    Подбор параметров логнормального распределения (mu, sigma)
    по сгруппированным данным о доходах.

    Параметры
    ---------
    lower : array-like
        Нижние границы интервалов.
    upper : array-like
        Верхние границы интервалов (np.inf для последнего открытого).
    shares_percent : array-like
        Доли населения в каждом интервале, в процентах.

    Возвращает
    ----------
    mu : float
        Параметр μ логнормального распределения.
    sigma : float
        Параметр σ логнормального распределения.
    fitted_probs : np.ndarray
        Теоретические доли по интервалам (в долях, не процентах).
    """
    lower = np.asarray(lower, dtype=float)
    upper = np.asarray(upper, dtype=float)
    shares_percent = np.asarray(shares_percent, dtype=float)

    observed = shares_percent / 100.0
    observed = observed / observed.sum()

    initial_mu = np.log(50000)
    initial_sigma = 0.8
    x0 = np.array([initial_mu, np.log(initial_sigma)])

    result = minimize(
        _objective,
        x0=x0,
        args=(lower, upper, observed),
        method="L-BFGS-B",
    )

    mu_hat = result.x[0]
    sigma_hat = np.exp(result.x[1])

    fitted = interval_probabilities(mu_hat, sigma_hat, lower, upper)
    fitted = fitted / fitted.sum()

    return mu_hat, sigma_hat, fitted


def gini_lognormal(sigma):
    """
    Коэффициент Джини для логнормального распределения:
    G = 2 * Φ(σ / √2) − 1
    """
    return 2 * norm.cdf(sigma / np.sqrt(2)) - 1
