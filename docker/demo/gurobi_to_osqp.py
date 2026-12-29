"""pytest plugin: solve the upstream tests that ask for GUROBI (commercial) with OSQP (free)."""
import cvxpy

_solve = cvxpy.Problem.solve


def solve(self, *args, **kwargs):
    if kwargs.get("solver") == "GUROBI":
        kwargs["solver"] = "OSQP"
        kwargs.pop("Presolve", None)
        kwargs.pop("NumericFocus", None)
    return _solve(self, *args, **kwargs)


cvxpy.Problem.solve = solve
