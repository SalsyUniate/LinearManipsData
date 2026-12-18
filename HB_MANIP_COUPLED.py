from __future__ import annotations
from typing import NamedTuple
import jax
from jax import config
import jax.numpy as jnp
import optimistix as optx
import polars as pl

# from kinamax.hbm import (
#     coeffs_derivative,
#     sine_forcing
# )

from scipy.optimize import minimize
import matplotlib.pyplot as plt
import numpy as np
import tqdm
import pandas as pd
from math import pi
from jax.typing import ArrayLike

import matplotlib 
matplotlib.rcParams["font.size"]=18
config.update("jax_enable_x64", True)
OBJECTIVE_SCALE = 1.0e10

########################
# A PIECE OF KINAMAX
########################


def coeffs_derivative(X: ArrayLike, wd: ArrayLike, order: int = 1) -> jax.Array:
    """
    HB coeff derivative.
    """
    if order < 0:
        raise ValueError("order must be a non-negative integer.")
    coeffs = coeffs_to_complex(X)
    harmonic_ids = jnp.arange(coeffs.size)
    dcoeffs = (1j * harmonic_ids * jnp.asarray(wd)) ** order * coeffs
    return complex_to_coeffs(dcoeffs)


def coeffs_to_complex(X: ArrayLike) -> jax.Array:
    """Convert stacked real Fourier coefficients to positive-frequency phasors."""
    coeffs = _coeff_values(X)
    N = _harmonic_order_count(coeffs)
    a0 = coeffs[0]
    a = coeffs[1 : N + 1]
    b = coeffs[N + 1 :]
    return jnp.concatenate([a0[None], a - 1j * b])


def complex_to_coeffs(C: ArrayLike) -> jax.Array:
    """Convert positive-frequency phasors back to stacked real coefficients."""
    complex_coeffs = jnp.asarray(C)
    if complex_coeffs.size < 1:
        raise ValueError("At least one complex coefficient is required.")
    a0 = jnp.real(complex_coeffs[0])
    a = jnp.real(complex_coeffs[1:])
    b = -jnp.imag(complex_coeffs[1:])
    real_dtype = jnp.real(complex_coeffs).dtype
    return jnp.concatenate([a0[None], a, b]).astype(real_dtype)


def _harmonic_order_count(coeffs: jax.Array) -> int:
    """Return the highest retained harmonic order for a stacked real vector."""
    size = coeffs.size
    if size < 1 or size % 2 == 0:
        raise ValueError("HBM coefficient vectors must have odd length 2*N + 1.")
    return (size - 1) // 2


def _coeff_values(X: ArrayLike) -> jax.Array:
    """Return the raw coefficient vector."""
    return jnp.asarray(X)


def fourier_zeros(order: int, dtype: ArrayLike = 0.0) -> jax.Array:
    """Build a zero coefficient vector up to harmonic ``order``."""
    if order < 0:
        raise ValueError("order must be >= 0.")
    return jnp.zeros(2 * order + 1, dtype=jnp.result_type(jnp.asarray(dtype)))


def sine_forcing(amplitude: ArrayLike, harmonic: int, order: int) -> jax.Array:
    """Build ``amplitude * sin(harmonic * wd * t)`` in stacked real form."""
    if order < 0:
        raise ValueError("order must be >= 0.")
    if harmonic < 1 or harmonic > order:
        raise ValueError("harmonic must satisfy 1 <= harmonic <= order.")
    coeffs = fourier_zeros(order=order, dtype=amplitude)
    return coeffs.at[order + harmonic].set(jnp.asarray(amplitude))


 ###### NYLON PARAMS ######
    # ## DAVID ##
    # w00     : float = 2*pi * 128.68
    # Cp0     : float = 3.88e-09 
    # km20    : float = 0.805
    # Q0      : float = 235
    # M0      : float = 9.89e-03 
    # chi0    : float = 0.505 #5.05e-1 
    # Rloss0  : float = 1.055e+08 
    # ## COUDE ##
    # w01     : float = 2*pi * 99.874
    # Cp1     : float = 6.613401e-09 
    # km21    : float = 0.31
    # Q1      : float = 130.
    # M1      : float = 9.9e-03 
    # chi1    : float = 0.56
    # Rloss1  : float = 1.77e+7
    # ## GENERAL ##
    # R   : float = 1.0
    # A   : float = 0.15
    # wd  : float = 2.0 * pi * 100.0
 ###########################

 ###### METAL PARAMS ######
    # ## DAVID ##
    # w00     : float = 2*pi * 130.68
    # Cp0     : float = 3.88e-09 
    # km20    : float = 0.81
    # Q0      : float = 235
    # M0      : float = 9.89e-03 
    # chi0    : float = 0.54 #5.05e-1 
    # Rloss0  : float = 5.055e+07
    # ## COUDE ##
    # w01     : float = 2*pi * 99.874
    # Cp1     : float = 6.613401e-09 
    # km21    : float = 0.31
    # Q1      : float = 130.
    # M1      : float = 9.9e-03 
    # chi1    : float = 0.56
    # Rloss1  : float = 1.77e+7
    # ## GENERAL ##
    # R   : float = 1.0
    # A   : float = 0.15
    # wd  : float = 2.0 * pi * 100.0
   ##########################

class DoubleResoParams(NamedTuple): ### METAL PARAMS ###
    ## DAVID ##
    w00     : float = 2*pi * 130.68
    Cp0     : float = 3.88e-09 
    km20    : float = 0.81
    Q0      : float = 235
    M0      : float = 9.89e-03 
    chi0    : float = 0.54 #5.05e-1 
    Rloss0  : float = 5.055e+07
    ## COUDE ##
    w01     : float = 2*pi * 99.874
    Cp1     : float = 6.613401e-09 
    km21    : float = 0.31
    Q1      : float = 130.
    M1      : float = 9.9e-03 
    chi1    : float = 0.56
    Rloss1  : float = 1.77e+7
    ## GENERAL ##
    R   : float = 1.0
    A   : float = 0.15
    wd  : float = 2.0 * pi * 100.0



def split_state(X: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    x0 = X[0:block_size]
    x1 = X[block_size : 2 * block_size]
    v = X[2 * block_size : 3 * block_size]
    return x0, x1, v


def stack_state(
    x0: jax.Array,
    x1: jax.Array,
    v: jax.Array,
) -> jax.Array:
    return jnp.concatenate([x0, x1, v])


def dual_linear_capa_residual(X: jax.Array, params: DoubleResoParams) -> jax.Array:
    M0 = params.M0
    M1 = params.M1
    km20 = params.km20
    km21 = params.km21
    wd = params.wd
    w00 = params.w00
    w01 = params.w01
    wd = params.wd
    Q0 = params.Q0
    Q1 = params.Q1
    Cp0 = params.Cp0
    Cp1 = params.Cp1
    chi0 = params.chi0
    chi1 = params.chi1
    Rloss0 = params.Rloss0
    Rloss1 = params.Rloss1
    R = params.R
    A = params.A

    alpha0 = jnp.sqrt(km20 * M0 * w00**2 * Cp0)
    alpha1 = jnp.sqrt(km21 * M1 * w01**2 * Cp1)

    x0, x1, v = split_state(X)
    forcing0 = sine_forcing(
        amplitude=A*chi0,
        harmonic=1,
        order=harmonic_order,
    )

    forcing1 = sine_forcing(
        amplitude=A*chi1,
        harmonic=1,
        order=harmonic_order,
    )

    dx0 = coeffs_derivative(x0, wd=wd, order=1)
    dx1 = coeffs_derivative(x1, wd=wd, order=1)
    ddx0 = coeffs_derivative(x0, wd=wd, order=2)
    ddx1 = coeffs_derivative(x1, wd=wd, order=2)
    dv = coeffs_derivative(v, wd=wd, order=1)

    R_p = 1/(1/R+1/Rloss0+1/Rloss1)
    res0 = ddx0 + (w00 / Q0) * dx0 + w00**2 * x0 + (alpha0 / M0) * v - forcing0
    res1 = ddx1 + (w01 / Q1) * dx1 + w01**2 * x1 - (alpha1 / M1) * v - forcing1
    res2 = alpha0 * dx0 - alpha1 * dx1 - (Cp0+Cp1) * dv - v/ R_p
    return stack_state(res0, res1, res2)


def solve_hb_orbit(params: DoubleResoParams) -> optx.Solution:
    solver = optx.Newton(rtol=1.0e-10, atol=1.0e-10)
    X0 = jnp.zeros(3 * block_size)
    return optx.root_find(
        dual_linear_capa_residual,
        solver,
        y0=X0,
        args=params,
        max_steps=64,
        throw=False,
    )


def calculate_power(X, params: DoubleResoParams) -> float:
    x0, x1, v = split_state(X)
    R = params.R
    power = jnp.sum(v[1:] ** 2) / (2.0 * R)
    return power


def power_from_x(u, args):
    R = jnp.exp(u[0])
    (fd,) = args
    wd = 2.0 * pi * fd
    params = DoubleResoParams(R=R, wd=wd)
    solution = solve_hb_orbit(params)
    Pout = calculate_power(solution.value, params)
    return Pout


def power_cost(u, args):
    Pout = power_from_x(u, args)
    return -Pout * OBJECTIVE_SCALE


jpower_cost = jax.jit(power_cost)

harmonic_order = 1
block_size = 2 * harmonic_order + 1
R_min = 1.0e0
R_max = 5.0e7
bnds = [
    (jnp.log(R_min), jnp.log(R_max)),
]
fd_grid = jnp.linspace(80.0, 162.0, 500)

R0 = 5.0e3
results = {"R": [], "fd": [], "Pout": [], "successful": []}
fun = lambda x, fd: float(jpower_cost(jnp.asarray(x), fd))
jac = lambda x, fd: np.array(jax.grad(jpower_cost)(jnp.asarray(x), fd), dtype=float)

for ifd in tqdm.tqdm(
    range(fd_grid.size), desc="Optimizing for drive frequencies", colour="green"
):
    fd = fd_grid[ifd]
    x0 = jnp.array([R0])
    sol = minimize(
        fun,
        x0=np.array(x0, dtype=float),
        args=(jnp.array([fd]),),
        method="L-BFGS-B",
        options={"maxiter": 1000},
        tol=1e-8,
        bounds=bnds,
    )
    Pout = power_from_x(sol.x, (jnp.array([fd]),))
    Ropt = jnp.exp(sol.x[0])
    results["R"].append(Ropt)
    results["fd"].append(fd)
    results["Pout"].append(Pout)
    results["successful"].append(sol.success)

results["R"] = np.array(results["R"])
results["Pout"] = np.array(results["Pout"])
results["fd"] = np.array(results["fd"])
succ = jnp.array(results["successful"])
print(f"Successful frequencies: {int(succ.sum())}/{succ.size}")
data = pd.DataFrame(results)

manip    = pl.read_parquet("results_for_figures/coupled_coudemaster_metal.parquet")

# fig = plt.figure(figsize=(12, 8))
# ax = fig.add_subplot(2, 1, 1)
# plt.title(f"Optimal Parameters vs Drive Frequency")
# plt.plot(data.fd, data.R, "-+r", label="R")
# plt.ylabel("Resistance [Ohm]")
# # plt.yscale("log")
# plt.grid()
# plt.legend()
# ax = fig.add_subplot(2, 1, 2)
# plt.plot(data.fd, data.Pout, "-+b", label="Total Out Power")
# plt.scatter(jnp.asarray(manip["f"]), jnp.asarray(manip["pow"]), marker = '+', label = "Manips")
# plt.xlabel("Drive frequency [Hz]")
# plt.ylabel("Power [W]")
# # plt.yscale("log")
# plt.grid()
# plt.legend()
# plt.tight_layout()
# # plt.savefig("HB_check_power.png", dpi=500)
# # plt.close("all")
# plt.show()


fig = plt.figure(figsize=(8, 6))
plt.plot(data.fd, data.Pout*1e6, "r", label="model")
plt.scatter(jnp.asarray(manip["f"]), jnp.asarray(manip["pow"])*1e6, marker = '+', label = "experiment")
plt.xlabel("Driving Frequency [Hz]")
plt.ylabel("Power [µW]")
# plt.title("Max power per frequency")
plt.legend()
plt.grid()
# plt.savefig("pics/coupled_coude_manip-hb_comparison.png", dpi=500)
plt.show()