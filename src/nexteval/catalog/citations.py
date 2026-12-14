"""Verified bibliographic records for the tool catalog.

Every entry here was confirmed against an authoritative bibliographic record
(Crossref, zbMATH Open, DBLP, arXiv, or the publisher's/author's own hosted
document) during the literature check. Entries that could not be
confirmed are absent rather than guessed, and two traps found during the check
are recorded in the notes so they are not reintroduced:

- there is no dedicated COBYQA journal paper; the authors designate the PhD
  thesis plus the software release as the citation;
- Powell never published a paper titled "LINCOA"; the citable source for that
  algorithm is the 2015 Mathematical Programming Computation paper.

Years follow the printed issue (zbMATH) rather than the online-first date, which
is why a few differ from what an automated Crossref bibliography would emit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Citation:
    key: str
    authors: str
    title: str
    venue: str
    year: int
    kind: str = "paper"  # paper | book | report | thesis | software
    doi: str | None = None
    arxiv: str | None = None
    url: str | None = None
    note: str | None = None

    def locator(self) -> str:
        if self.doi:
            return f"https://doi.org/{self.doi}"
        if self.arxiv:
            return f"https://arxiv.org/abs/{self.arxiv}"
        return self.url or ""

    def render(self) -> str:
        parts = [f"{self.authors}, \"{self.title}\", {self.venue}, {self.year}"]
        locator = self.locator()
        if locator:
            parts.append(locator)
        return ". ".join(parts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "authors": self.authors,
            "title": self.title,
            "venue": self.venue,
            "year": self.year,
            "kind": self.kind,
            "doi": self.doi,
            "arxiv": self.arxiv,
            "url": self.url,
            "note": self.note,
        }


_ENTRIES: tuple[Citation, ...] = (
    # ---- model-based DFO, trust regions, interpolation geometry -------------
    Citation(
        key="conn-scheinberg-vicente-2009",
        authors="A. R. Conn, K. Scheinberg and L. N. Vicente",
        title="Introduction to Derivative-Free Optimization",
        venue="MPS-SIAM Series on Optimization 8, SIAM",
        year=2009,
        kind="book",
        doi="10.1137/1.9780898718768",
        note="Standard reference for poisedness, sample-set geometry and model-based DFO.",
    ),
    Citation(
        key="larson-menickelly-wild-2019",
        authors="J. Larson, M. Menickelly and S. M. Wild",
        title="Derivative-free optimization methods",
        venue="Acta Numerica 28, 287-404",
        year=2019,
        doi="10.1017/S0962492919000060",
        arxiv="1904.11585",
        note="Survey; source of the generic trust-region ratio test (Algorithm 3), the "
        "model coefficient counts, and the Lambda-poisedness statement used here.",
    ),
    Citation(
        key="audet-hare-2017",
        authors="C. Audet and W. Hare",
        title="Derivative-Free and Blackbox Optimization",
        venue="Springer Series in Operations Research and Financial Engineering, Springer",
        year=2017,
        kind="book",
        doi="10.1007/978-3-319-68913-5",
        note="A second edition (2026, doi 10.1007/978-3-032-00906-7) exists; chapter and "
        "theorem numbering differs between editions.",
    ),
    Citation(
        key="conn-gould-toint-2000",
        authors="A. R. Conn, N. I. M. Gould and P. L. Toint",
        title="Trust-Region Methods",
        venue="MPS-SIAM Series on Optimization 1, SIAM",
        year=2000,
        kind="book",
        doi="10.1137/1.9780898719857",
    ),
    Citation(
        key="nocedal-wright-2006",
        authors="J. Nocedal and S. J. Wright",
        title="Numerical Optimization",
        venue="2nd edition, Springer Series in Operations Research and Financial Engineering",
        year=2006,
        kind="book",
        doi="10.1007/978-0-387-40065-5",
        note="Trust-region framework in Chapter 4; derivative-free methods in Chapter 9.",
    ),
    Citation(
        key="powell-1994-cobyla",
        authors="M. J. D. Powell",
        title="A direct search optimization method that models the objective and "
        "constraint functions by linear interpolation",
        venue="Advances in Optimization and Numerical Analysis, Mathematics and Its "
        "Applications 275, Kluwer, 51-67",
        year=1994,
        doi="10.1007/978-94-015-8330-5_4",
    ),
    Citation(
        key="powell-2002-uobyqa",
        authors="M. J. D. Powell",
        title="UOBYQA: unconstrained optimization by quadratic approximation",
        venue="Mathematical Programming 92(3), 555-582",
        year=2002,
        doi="10.1007/s101070100290",
    ),
    Citation(
        key="powell-2003-diagonal",
        authors="M. J. D. Powell",
        title="On trust region methods for unconstrained minimization without derivatives",
        venue="Mathematical Programming 97(3), 605-623",
        year=2003,
        doi="10.1007/s10107-003-0430-6",
        note="Source for quadratic models with a diagonal Hessian (2n+1 coefficients).",
    ),
    Citation(
        key="powell-2004-frobenius",
        authors="M. J. D. Powell",
        title="Least Frobenius norm updating of quadratic models that satisfy "
        "interpolation conditions",
        venue="Mathematical Programming 100(1), 183-215",
        year=2004,
        doi="10.1007/s10107-003-0490-7",
        note="Printed issue is 2004; Crossref reports the 2003 online-first date.",
    ),
    Citation(
        key="powell-2006-newuoa",
        authors="M. J. D. Powell",
        title="The NEWUOA software for unconstrained optimization without derivatives",
        venue="Large-Scale Nonlinear Optimization, Nonconvex Optimization and Its "
        "Applications 83, Springer, 255-297",
        year=2006,
        doi="10.1007/0-387-30065-1_16",
    ),
    Citation(
        key="powell-2009-bobyqa",
        authors="M. J. D. Powell",
        title="The BOBYQA algorithm for bound constrained optimization without derivatives",
        venue="Technical report DAMTP 2009/NA06, University of Cambridge",
        year=2009,
        kind="report",
        url="https://www.damtp.cam.ac.uk/user/na/NA_papers/NA2009_06.pdf",
        note="Section 6 gives the ratio thresholds 0.1 and 0.7 actually implemented in "
        "the NEWUOA/BOBYQA family, and the radius update anchored on the step length.",
    ),
    Citation(
        key="conn-scheinberg-vicente-2008-geometry",
        authors="A. R. Conn, K. Scheinberg and L. N. Vicente",
        title="Geometry of interpolation sets in derivative free optimization",
        venue="Mathematical Programming 111(1-2), 141-172",
        year=2008,
        doi="10.1007/s10107-006-0073-5",
        note="Printed issue is 2008; the frequently cited 2006/2007 dates are "
        "online-first artifacts.",
    ),
    Citation(
        key="conn-scheinberg-vicente-2008-underdetermined",
        authors="A. R. Conn, K. Scheinberg and L. N. Vicente",
        title="Geometry of sample sets in derivative-free optimization: polynomial "
        "regression and underdetermined interpolation",
        venue="IMA Journal of Numerical Analysis 28(4), 721-748",
        year=2008,
        doi="10.1093/imanum/drn046",
    ),
    Citation(
        key="conn-scheinberg-vicente-2009-convergence",
        authors="A. R. Conn, K. Scheinberg and L. N. Vicente",
        title="Global convergence of general derivative-free trust-region algorithms to "
        "first- and second-order critical points",
        venue="SIAM Journal on Optimization 20(1), 387-415",
        year=2009,
        doi="10.1137/060673424",
    ),
    Citation(
        key="ragonneau-zhang-2024-pdfo",
        authors="T. M. Ragonneau and Z. Zhang",
        title="PDFO: a cross-platform package for Powell's derivative-free optimization "
        "solvers",
        venue="Mathematical Programming Computation 16(4), 535-559",
        year=2024,
        doi="10.1007/s12532-024-00257-9",
    ),
    Citation(
        key="ragonneau-zhang-2024-interpolation-set",
        authors="T. M. Ragonneau and Z. Zhang",
        title="An optimal interpolation set for model-based derivative-free optimization "
        "methods",
        venue="Optimization Methods and Software 39(4), 898-910",
        year=2024,
        doi="10.1080/10556788.2024.2330635",
        arxiv="2302.09992",
    ),
    # ---- direct search, positive bases, simplex gradients -------------------
    Citation(
        key="davis-1954",
        authors="C. Davis",
        title="Theory of positive linear dependence",
        venue="American Journal of Mathematics 76(4), 733-746",
        year=1954,
        doi="10.2307/2372648",
    ),
    Citation(
        key="torczon-1997",
        authors="V. Torczon",
        title="On the convergence of pattern search algorithms",
        venue="SIAM Journal on Optimization 7(1), 1-25",
        year=1997,
        doi="10.1137/S1052623493250780",
    ),
    Citation(
        key="audet-dennis-2003-gps",
        authors="C. Audet and J. E. Dennis, Jr.",
        title="Analysis of generalized pattern searches",
        venue="SIAM Journal on Optimization 13(3), 889-903",
        year=2003,
        doi="10.1137/S1052623400378742",
        note="zbMATH and the secondary literature use 2003; Crossref/DBLP report 2002.",
    ),
    Citation(
        key="audet-dennis-2006-mads",
        authors="C. Audet and J. E. Dennis, Jr.",
        title="Mesh adaptive direct search algorithms for constrained optimization",
        venue="SIAM Journal on Optimization 17(1), 188-217",
        year=2006,
        doi="10.1137/040603371",
        note="LTMADS has no separate paper; it is the first MADS instance, introduced here. "
        "See also the erratum, SIAM J. Optim. 18(4), 1501-1503, doi 10.1137/060671267.",
    ),
    Citation(
        key="abramson-2009-orthomads",
        authors="M. A. Abramson, C. Audet, J. E. Dennis, Jr. and S. Le Digabel",
        title="OrthoMADS: a deterministic MADS instance with orthogonal directions",
        venue="SIAM Journal on Optimization 20(2), 948-966",
        year=2009,
        doi="10.1137/080716980",
        note="Source of the Householder construction used for orthogonal poll bases.",
    ),
    Citation(
        key="kolda-lewis-torczon-2003",
        authors="T. G. Kolda, R. M. Lewis and V. Torczon",
        title="Optimization by direct search: new perspectives on some classical and "
        "modern methods",
        venue="SIAM Review 45(3), 385-482",
        year=2003,
        doi="10.1137/S003614450242889",
    ),
    Citation(
        key="audet-2011-positive-basis",
        authors="C. Audet",
        title="A short proof on the cardinality of maximal positive bases",
        venue="Optimization Letters 5(1), 191-194",
        year=2011,
        doi="10.1007/s11590-010-0229-3",
    ),
    Citation(
        key="coope-price-2002",
        authors="I. D. Coope and C. J. Price",
        title="Positive bases in numerical optimization",
        venue="Computational Optimization and Applications 21(2), 169-175",
        year=2002,
        doi="10.1023/A:1013760716801",
    ),
    Citation(
        key="regis-2016",
        authors="R. G. Regis",
        title="On the properties of positive spanning sets and positive bases",
        venue="Optimization and Engineering 17(1), 229-262",
        year=2016,
        doi="10.1007/s11081-015-9286-x",
    ),
    Citation(
        key="le-digabel-2011-nomad",
        authors="S. Le Digabel",
        title="Algorithm 909: NOMAD: nonlinear optimization with the MADS algorithm",
        venue="ACM Transactions on Mathematical Software 37(4), Article 44",
        year=2011,
        doi="10.1145/1916461.1916468",
    ),
    Citation(
        key="kelley-1999",
        authors="C. T. Kelley",
        title="Iterative Methods for Optimization",
        venue="Frontiers in Applied Mathematics 18, SIAM",
        year=1999,
        kind="book",
        doi="10.1137/1.9781611970920",
        note="Simplex gradients and their error bounds, Section 6.2.",
    ),
    Citation(
        key="bortz-kelley-1998",
        authors="D. M. Bortz and C. T. Kelley",
        title="The simplex gradient and noisy optimization problems",
        venue="Computational Methods for Optimal Design and Control, Progress in Systems "
        "and Control Theory 24, Birkhauser, 77-90",
        year=1998,
        doi="10.1007/978-1-4612-1780-0_5",
    ),
    Citation(
        key="custodio-vicente-2007",
        authors="A. L. Custodio and L. N. Vicente",
        title="Using sampling and simplex derivatives in pattern search methods",
        venue="SIAM Journal on Optimization 18(2), 537-555",
        year=2007,
        doi="10.1137/050646706",
    ),
    Citation(
        key="nelder-mead-1965",
        authors="J. A. Nelder and R. Mead",
        title="A simplex method for function minimization",
        venue="The Computer Journal 7(4), 308-313",
        year=1965,
        doi="10.1093/comjnl/7.4.308",
    ),
    Citation(
        key="lagarias-1998",
        authors="J. C. Lagarias, J. A. Reeds, M. H. Wright and P. E. Wright",
        title="Convergence properties of the Nelder-Mead simplex method in low dimensions",
        venue="SIAM Journal on Optimization 9(1), 112-147",
        year=1998,
        doi="10.1137/S1052623496303470",
    ),
    # ---- finite differences and noise estimation ---------------------------
    Citation(
        key="gill-1983-forward-difference",
        authors="P. E. Gill, W. Murray, M. A. Saunders and M. H. Wright",
        title="Computing forward-difference intervals for numerical optimization",
        venue="SIAM Journal on Scientific and Statistical Computing 4(2), 310-321",
        year=1983,
        doi="10.1137/0904025",
        note="The journal was 'SIAM J. Sci. Stat. Comput.' in 1983; it was renamed SISC "
        "in 1993, and many bibliographies propagate the anachronistic name.",
    ),
    Citation(
        key="more-wild-2011-noise",
        authors="J. J. More and S. M. Wild",
        title="Estimating computational noise",
        venue="SIAM Journal on Scientific Computing 33(3), 1292-1314",
        year=2011,
        doi="10.1137/100786125",
        note="The ECNoise procedure; defines the noise level used by the step-size rules.",
    ),
    Citation(
        key="more-wild-2012-derivatives",
        authors="J. J. More and S. M. Wild",
        title="Estimating derivatives of noisy simulations",
        venue="ACM Transactions on Mathematical Software 38(3), Article 19",
        year=2012,
        doi="10.1145/2168773.2168777",
        note="Near-optimal difference parameters: forward h ~ (eps/mu)^(1/2) with error "
        "of order eps^(1/2); central h ~ (3 eps/mu)^(1/3) with error of order eps^(2/3).",
    ),
    Citation(
        key="berahas-2022-gradient-approximations",
        authors="A. S. Berahas, L. Cao, K. Choromanski and K. Scheinberg",
        title="A theoretical and empirical comparison of gradient approximations in "
        "derivative-free optimization",
        venue="Foundations of Computational Mathematics 22(2), 507-560",
        year=2022,
        doi="10.1007/s10208-021-09513-z",
        arxiv="1905.01332",
        note="Best single source for the Gaussian-smoothing estimator and its bias and "
        "variance as functions of the smoothing parameter and the dimension; the variance "
        "carries an explicit (n+2)(n+4) factor.",
    ),
    Citation(
        key="shi-2022-fd-interval",
        authors="H.-J. M. Shi, Y. Xie, M. Q. Xuan and J. Nocedal",
        title="Adaptive finite-difference interval estimation for noisy derivative-free "
        "optimization",
        venue="arXiv preprint",
        year=2022,
        arxiv="2110.06380",
    ),
    # ---- zeroth-order estimators and smoothing ----------------------------
    Citation(
        key="nesterov-spokoiny-2017",
        authors="Y. Nesterov and V. Spokoiny",
        title="Random gradient-free minimization of convex functions",
        venue="Foundations of Computational Mathematics 17(2), 527-566",
        year=2017,
        doi="10.1007/s10208-015-9296-2",
        note="Printed issue 2017; the online-first date 2015 is widely miscited. The "
        "original CORE Discussion Paper 2011/1 is by Nesterov alone.",
    ),
    Citation(
        key="ghadimi-lan-2013",
        authors="S. Ghadimi and G. Lan",
        title="Stochastic first- and zeroth-order methods for nonconvex stochastic "
        "programming",
        venue="SIAM Journal on Optimization 23(4), 2341-2368",
        year=2013,
        doi="10.1137/120880811",
    ),
    Citation(
        key="flaxman-2005",
        authors="A. D. Flaxman, A. T. Kalai and H. B. McMahan",
        title="Online convex optimization in the bandit setting: gradient descent without "
        "a gradient",
        venue="Proceedings of the 16th Annual ACM-SIAM Symposium on Discrete Algorithms "
        "(SODA '05), 385-394",
        year=2005,
        note="No registered DOI exists for this paper; the ACM 10.5555 identifier is a "
        "placeholder. Cite proceedings and pages.",
    ),
    Citation(
        key="duchi-2015",
        authors="J. C. Duchi, M. I. Jordan, M. J. Wainwright and A. Wibisono",
        title="Optimal rates for zero-order convex optimization: the power of two function "
        "evaluations",
        venue="IEEE Transactions on Information Theory 61(5), 2788-2806",
        year=2015,
        doi="10.1109/TIT.2015.2409256",
        arxiv="1312.2139",
    ),
    Citation(
        key="salimans-2017",
        authors="T. Salimans, J. Ho, X. Chen, S. Sidor and I. Sutskever",
        title="Evolution strategies as a scalable alternative to reinforcement learning",
        venue="arXiv preprint",
        year=2017,
        arxiv="1703.03864",
    ),
    Citation(
        key="maggiar-2018",
        authors="A. Maggiar, A. Wachter, I. S. Dolinskaya and J. Staum",
        title="A derivative-free trust-region algorithm for the optimization of functions "
        "smoothed via Gaussian convolution using adaptive multiple importance sampling",
        venue="SIAM Journal on Optimization 28(2), 1478-1507",
        year=2018,
        doi="10.1137/15M1031679",
    ),
    # ---- evolution strategies ---------------------------------------------
    Citation(
        key="hansen-ostermeier-2001",
        authors="N. Hansen and A. Ostermeier",
        title="Completely derandomized self-adaptation in evolution strategies",
        venue="Evolutionary Computation 9(2), 159-195",
        year=2001,
        doi="10.1162/106365601750190398",
    ),
    Citation(
        key="hansen-2016-tutorial",
        authors="N. Hansen",
        title="The CMA evolution strategy: a tutorial",
        venue="arXiv preprint (v2, 2023)",
        year=2016,
        arxiv="1604.00772",
        note="Equation numbering and the default recombination weights differ between "
        "versions; the rank-mu update is Eq. (16) and lambda = 4 + floor(3 ln n) is "
        "Eq. (48) in v2. Section 3.2 gives the covariance learning horizon n^2/mu_eff.",
    ),
    Citation(
        key="wierstra-2014-nes",
        authors="D. Wierstra, T. Schaul, T. Glasmachers, Y. Sun, J. Peters and "
        "J. Schmidhuber",
        title="Natural evolution strategies",
        venue="Journal of Machine Learning Research 15(27), 949-980",
        year=2014,
        url="https://www.jmlr.org/papers/v15/wierstra14a.html",
    ),
    Citation(
        key="ollivier-2017-igo",
        authors="Y. Ollivier, L. Arnold, A. Auger and N. Hansen",
        title="Information-geometric optimization algorithms: a unifying picture via "
        "invariance principles",
        venue="Journal of Machine Learning Research 18(18), 1-65",
        year=2017,
        url="https://jmlr.org/papers/v18/14-467.html",
    ),
    Citation(
        key="ros-hansen-2008-sepcma",
        authors="R. Ros and N. Hansen",
        title="A simple modification in CMA-ES achieving linear time and space complexity",
        venue="Parallel Problem Solving from Nature (PPSN X), LNCS 5199, 296-305",
        year=2008,
        doi="10.1007/978-3-540-87700-4_30",
    ),
    Citation(
        key="jastrebski-arnold-2006",
        authors="G. A. Jastrebski and D. V. Arnold",
        title="Improving evolution strategies through active covariance matrix adaptation",
        venue="IEEE Congress on Evolutionary Computation (CEC 2006), 2814-2821",
        year=2006,
        doi="10.1109/CEC.2006.1688662",
    ),
    Citation(
        key="auger-hansen-2005-ipop",
        authors="A. Auger and N. Hansen",
        title="A restart CMA evolution strategy with increasing population size",
        venue="IEEE Congress on Evolutionary Computation (CEC 2005), vol. 2, 1769-1776",
        year=2005,
        doi="10.1109/CEC.2005.1554902",
    ),
    Citation(
        key="hansen-2010-bbob-comparison",
        authors="N. Hansen, A. Auger, R. Ros, S. Finck and P. Posik",
        title="Comparing results of 31 algorithms from the black-box optimization "
        "benchmarking BBOB-2009",
        venue="GECCO '10 Companion, 1689-1696",
        year=2010,
        doi="10.1145/1830761.1830790",
        note="Budget-dependence evidence: below 500D, NEWUOA/MCS/GLOBAL lead; CMA-ES "
        "variants become superior only for larger budgets. In 2-D, Nelder-Mead leads "
        "except below roughly 20D evaluations.",
    ),
    Citation(
        key="nomura-2021-warm-starting-cmaes",
        authors="M. Nomura, S. Watanabe, Y. Akimoto, Y. Ozaki and M. Onishi",
        title="Warm starting CMA-ES for hyperparameter optimization",
        venue="Proceedings of the AAAI Conference on Artificial Intelligence 35(10), "
        "9188-9196",
        year=2021,
        doi="10.1609/aaai.v35i10.17109",
        arxiv="2012.06932",
        note="States that under a severely limited evaluation budget CMA-ES exhausts the "
        "budget in its adaptation phase without improving.",
    ),
    # ---- space-filling designs and computer experiments -------------------
    Citation(
        key="mckay-1979-lhs",
        authors="M. D. McKay, R. J. Beckman and W. J. Conover",
        title="A comparison of three methods for selecting values of input variables in "
        "the analysis of output from a computer code",
        venue="Technometrics 21(2), 239-245",
        year=1979,
        doi="10.2307/1268522",
        note="The origin of Latin hypercube sampling.",
    ),
    Citation(
        key="halton-1960",
        authors="J. H. Halton",
        title="On the efficiency of certain quasi-random sequences of points in evaluating "
        "multi-dimensional integrals",
        venue="Numerische Mathematik 2(1), 84-90",
        year=1960,
        doi="10.1007/BF01386213",
    ),
    Citation(
        key="johnson-1990-maximin",
        authors="M. E. Johnson, L. M. Moore and D. Ylvisaker",
        title="Minimax and maximin distance designs",
        venue="Journal of Statistical Planning and Inference 26(2), 131-148",
        year=1990,
        doi="10.1016/0378-3758(90)90122-B",
    ),
    Citation(
        key="morris-mitchell-1995",
        authors="M. D. Morris and T. J. Mitchell",
        title="Exploratory designs for computational experiments",
        venue="Journal of Statistical Planning and Inference 43(3), 381-402",
        year=1995,
        doi="10.1016/0378-3758(94)00035-T",
        note="Maximin Latin hypercube designs.",
    ),
    # ---- Gaussian-process / Bayesian optimization -------------------------
    Citation(
        key="jones-1998-ego",
        authors="D. R. Jones, M. Schonlau and W. J. Welch",
        title="Efficient global optimization of expensive black-box functions",
        venue="Journal of Global Optimization 13(4), 455-492",
        year=1998,
        doi="10.1023/A:1008306431147",
    ),
    Citation(
        key="shahriari-2016",
        authors="B. Shahriari, K. Swersky, Z. Wang, R. P. Adams and N. de Freitas",
        title="Taking the human out of the loop: a review of Bayesian optimization",
        venue="Proceedings of the IEEE 104(1), 148-175",
        year=2016,
        doi="10.1109/JPROC.2015.2494218",
    ),
    # ---- simulation optimization and noisy objectives ---------------------
    Citation(
        key="kiefer-wolfowitz-1952",
        authors="J. Kiefer and J. Wolfowitz",
        title="Stochastic estimation of the maximum of a regression function",
        venue="The Annals of Mathematical Statistics 23(3), 462-466",
        year=1952,
        doi="10.1214/aoms/1177729392",
    ),
    Citation(
        key="spall-1992-spsa",
        authors="J. C. Spall",
        title="Multivariate stochastic approximation using a simultaneous perturbation "
        "gradient approximation",
        venue="IEEE Transactions on Automatic Control 37(3), 332-341",
        year=1992,
        doi="10.1109/9.119632",
    ),
    Citation(
        key="chen-2000-ocba",
        authors="C.-H. Chen, J. Lin, E. Yucesan and S. E. Chick",
        title="Simulation budget allocation for further enhancing the efficiency of "
        "ordinal optimization",
        venue="Discrete Event Dynamic Systems 10(3), 251-270",
        year=2000,
        doi="10.1023/A:1008349927281",
    ),
    Citation(
        key="shashaani-2018-astrodf",
        authors="S. Shashaani, F. S. Hashemi and R. Pasupathy",
        title="ASTRO-DF: a class of adaptive sampling trust-region algorithms for "
        "derivative-free stochastic optimization",
        venue="SIAM Journal on Optimization 28(4), 3145-3176",
        year=2018,
        doi="10.1137/15M1042425",
    ),
    Citation(
        key="pronzato-2017",
        authors="L. Pronzato",
        title="Minimax and maximin space-filling designs: some properties and methods "
        "for construction",
        venue="Journal de la Societe Francaise de Statistique 158(1), 7-36",
        year=2017,
        url="https://www.numdam.org/item/JSFS_2017__158_1_7_0/",
        note="Equation (4) gives the covering-radius lower bound "
        "R*_n = (vol(X) / (n V_d))^(1/d). The author scopes the space-filling literature "
        "to dimensions up to about ten.",
    ),
    Citation(
        key="joseph-2015-maxpro",
        authors="V. R. Joseph, E. Gul and S. Ba",
        title="Maximum projection designs for computer experiments",
        venue="Biometrika 102(2), 371-380",
        year=2015,
        doi="10.1093/biomet/asv002",
        note="Maximin and minimax designs can project poorly onto the low-dimensional "
        "subspaces that matter when only a few factors are active.",
    ),
    Citation(
        key="sacks-1989",
        authors="J. Sacks, W. J. Welch, T. J. Mitchell and H. P. Wynn",
        title="Design and analysis of computer experiments",
        venue="Statistical Science 4(4), 409-423",
        year=1989,
        doi="10.1214/ss/1177012413",
    ),
)

CITATIONS: dict[str, Citation] = {entry.key: entry for entry in _ENTRIES}


def citation(key: str) -> Citation:
    try:
        return CITATIONS[key]
    except KeyError:
        raise KeyError(
            f"Unknown citation key {key!r}. Add a verified record to "
            "nexteval.catalog.citations rather than citing from memory."
        ) from None


def render_bibliography(keys: tuple[str, ...] | None = None) -> str:
    selected = sorted(keys or tuple(CITATIONS), key=lambda key: CITATIONS[key].year)
    lines = []
    for key in selected:
        entry = citation(key)
        lines.append(f"- `{key}` — {entry.render()}")
        if entry.note:
            lines.append(f"  - {entry.note}")
    return "\n".join(lines)
