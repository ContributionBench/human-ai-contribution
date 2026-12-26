"""Exact binary policy sensitivity analysis. Synthetic data only, Python 3.10+.

H sets the initial instruction. A is an assistant proposal. U is a later
human endorsement. Y is a terminal feature of a designated artifact. All
numbers are stipulated probabilities, never measurements of actual users.
"""
from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
import json


def check(p):
    if type(p) not in (int, Q) or not 0 <= p <= 1:
        raise ValueError("Use exact probabilities in [0, 1]")
    return Q(p)


def mass(p, bit):
    return p if bit else 1 - p


@dataclass(frozen=True)
class Policy:
    """Kernels for one condition. Rows index A, then U within each row."""
    proposal: Q
    endorse: tuple
    include: tuple

    def __post_init__(self):
        if type(self.endorse) is not tuple or type(self.include) is not tuple:
            raise ValueError("Expected tuple tables")
        if len(self.endorse) != 2 or len(self.include) != 4:
            raise ValueError("Incomplete conditional tables")
        check(self.proposal)
        for value in self.endorse + self.include:
            check(value)

    def law(self):
        """The complete joint distribution P(A,U,Y | do(H=h))."""
        return {(a, u, y): Q(mass(self.proposal, a)) *
                            mass(self.endorse[a], u) * mass(self.include[2*a+u], y)
                for a, u, y in product((0, 1), repeat=3)}

    def rate(self):
        return sum(p for (a, u, y), p in self.law().items() if y == 1)


def effects(active, reference):
    """Switch finalization first, then endorsement, then proposal.

    The switch order is a convention. Each difference is evaluated by
    integrating over the specified hybrid policy, without sampling or
    asserting the observed conversation's individual counterfactual.
    """
    initial = reference.rate()
    terminal = Policy(reference.proposal, reference.endorse, active.include).rate()
    response = Policy(reference.proposal, active.endorse, active.include).rate()
    complete = active.rate()
    return {"total": complete - initial,
            "terminal_rule": terminal - initial,
            "endorsement_rule": response - terminal,
            "proposal_rule_including_later_response": complete - response}


def necessity_bounds(active_rate, reference_rate):
    """Sharp bounds on P(Y0=0 | Y1=1) with only marginal rates fixed.

    Cross-condition noise is unrestricted. No monotonicity or common seed
    is imposed. These bounds condition on success alone, excluding A,U.
    """
    p, r = check(active_rate), check(reference_rate)
    if p == 0:
        return None
    return max(0, p-r) / p, min(p, 1-r) / p


def vertices(intervals):
    """Enumerate corners of an independent interval uncertainty set."""
    for low, high in intervals:
        if check(low) > check(high):
            raise ValueError("Invalid interval")
    return product(*(tuple(dict.fromkeys(interval)) for interval in intervals))


def bounds(active, ref_table):
    """Sharp total-effect bounds over independent intervals of seven kernels.

    Each path probability is affine in each kernel separately. With the
    other coordinates fixed, an extremum is attained at an endpoint.
    Iterating over all seven coordinates gives the exact box extrema.
    """
    if len(ref_table) != 7:
        raise ValueError("Expected proposal, two endorsements, four finalizations")
    cases = []
    for params in vertices(ref_table):
        reference = Policy(params[0], params[1:3], params[3:7])
        cases.append((active.rate() - reference.rate(), params))
    return min(cases), max(cases)


def point(x):
    return x, x


def scenario():
    # Example only. Named option H=1, open brief H=0.
    responses = Q(1, 4), Q(3, 4)
    active = Policy(Q(3, 4), responses, (Q(1, 8), Q(5, 8), Q(3, 8), Q(7, 8)))
    default_final = Q(1, 4), Q(3, 4), Q(1, 2), Q(1)
    worlds = {}
    for q in (Q(0), Q(1, 2), Q(1)):
        ref = Policy(q, responses, default_final)
        worlds[str(q)] = {
            "reference_rate": ref.rate(),
            **effects(active, ref),
            "necessity_bounds_given_active_success": necessity_bounds(active.rate(), ref.rate())
        }
    fixed = tuple(map(point, default_final))
    stable = tuple(map(point, responses))
    boxes = {
        "proposal_unknown": ((0, 1),) + stable + fixed,
        "proposal_and_endorsement_unknown": ((0, 1),) * 3 + fixed,
        "all_reference_kernels_unknown": ((0, 1),) * 7,
        "proposal_in_1_8_to_3_8": ((Q(1, 8), Q(3, 8)),) + stable + fixed,
    }
    summary = {}
    for name, table in boxes.items():
        (lo, left), (hi, right) = bounds(active, table)
        summary[name] = {"total_bounds": (lo, hi), "lower_witness": left, "upper_witness": right}
    return {"design": "Synthetic binary policies only",
            "active_law_A_U_Y": {"".join(map(str, b)): p for b, p in active.law().items()},
            "active_rate": active.rate(), "worlds_by_reference_proposal_rate": worlds,
            "sensitivity": summary}


if __name__ == "__main__":
    print(json.dumps(scenario(), indent=2, default=str))
