##############
Advanced usage
##############

Bands and model order
=====================

``--bands`` accepts a range (``D1-D8``) or a list (``D1,D2,D4``); ``--order m,n``
sets the trend and cycle order (for example ``2,4``). In Python these are
``bands=`` and ``order=(m, n)``. Higher bands absorb overtides and compound tides.
By default the highest two fitted bands are *sacrificial*: they carry no passband
requirement and exist to keep high-frequency content away from the subtide, the
noise and the main bands.

Slope memory (damped trend)
---------------------------

The subtide trend (``m = 2``) has a level and a slope. By default the slope has a finite
memory: ``--slope-memory 48h`` (Python ``slope_memory="48h"``; hours or any duration such
as ``24h`` or ``2D``). ``--slope-memory inf`` (Python ``slope_memory=None`` or ``"inf"``)
gives the undamped integrated random walk of earlier versions. The model is
``mu_t = mu_(t-1) + beta_(t-1)``, ``beta_t = phi beta_(t-1) + zeta_t``, with
``phi = exp(-step / tau)`` held fixed, so ``tau`` is the e-folding time of the slope. Its
pseudo-spectrum is

.. math::

   S_\mu(\omega) = \frac{\sigma^2_\zeta}{(2 - 2\cos\omega)(1 - 2\phi\cos\omega + \phi^2)},

which rolls off like the undamped trend (:math:`\omega^{-4}`) above the corner
:math:`f_c \approx 1/(2\pi\tau)` and like a random walk below it. With ``tau`` of a day or
more the steady-state gains, and so the filter requirements, are almost unchanged.
The difference is at gaps and ends: a forecast carries the slope at the gap start for
only about ``tau`` (``mu + beta tau / step`` at most), and a bridge across a gap much longer
than ``tau`` stops following the slopes at the gap ends. The slope state is stationary
(prior variance :math:`\sigma^2_\zeta/(1-\phi^2)`), so one fewer observation is dropped
from the diffuse likelihood. The fit YAML stores ``model: slope_memory_h``; files without
it are undamped. ``scha.fit`` requires ``m >= 2``.

In gap cross-validation at five Delta stations (D1-D8, both cycle orders, gaps of
6-96 h), 48 h never made the smoother worse by more than 1.4% and improved the one-sided
forecast by a median of about 8%; 24 h was better on average but cost about 10% at 72 h
gaps at a river station with sustained trends (Freeport). To check whether 24 h is safe
for a record, fit both, starting the second from the first, and keep 24 h only if its
log-likelihood is not lower:

.. code-block:: bash

   scha fit series.csv -o fit48.yaml --bands D1-D8
   scha fit series.csv -o fit24.yaml --bands D1-D8 --slope-memory 24h --start fit48.yaml

The summary of each fit prints ``loglik``. At the five stations this rule chose 24 h
where cross-validation found it neutral or better, and kept 48 h at Freeport.

Starting values
---------------

Without ``--start`` the fit starts from the periodogram (:func:`scha.start.auto_start`).
A poor start can lead the optimiser to a local optimum in which the D1 band takes over
the subtide (crossover near 0.05 cpd, a tiny ``sigma2_zeta``). The default
``sub_cross`` requirement of 0.15 cpd rules this out without binding on sane fits, and a
warning is logged if a fit's crossover lies at 0.05 cpd. ``--start fit.yaml`` starts from
an earlier fit (same bands and step), and ``--prefit-undamped`` first fits the undamped
model and starts the damped fit from it.

Gain requirements
=================

The constrained method keeps each band on its tidal lines through requirements
stated as steady-state smoother gains. In Python they are given as a
:class:`scha.requirements.Requirements` object (or a dict):

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Python (default)
     - CLI flag
     - Meaning
   * - ``delta`` (0.01)
     - ``--delta``
     - each band's gain is at least ``1 - delta`` on its named tidal lines
   * - ``eps`` (0.01)
     - ``--eps``
     - subtide gain is at most ``eps`` at the gaps between bands and above the last
       band
   * - ``sacrificial`` (2)
     - ``--sacrificial``
     - bands without a passband requirement: a count of the highest bands, or a spec
       such as ``D5-D6``
   * - ``sub_cross`` (0.15)
     - ``--sub-cross``
     - require the subtide gain to be at least the D1 gain at this frequency (cpd); the
       default is a guard against D1 taking over the subtide, ``none`` removes it
   * - ``sub_pass``
     - ``--sub-pass``
     - require a subtide passband up to this frequency (cpd)
   * - ``post_filter`` (``"18h"``)
     - ``--post-filter``
     - cosine-Lanczos cutoff applied to the subtide; ``none`` turns it off
   * - ``harmonic_cap``
     - ``--harmonic-cap``
     - each band's gain is at most this on the lines of every tidal harmonic that no
       required band holds (sacrificial or unfitted bands, and multiples of M1 above
       D10), except the band's own lines

The harmonic cap guards against runaways in which one band takes over harmonics
that no required band holds, absorbing their energy and much of the noise. The
band may widen (usually the top or a sacrificial band), or a distant band may grow
a large variance whose skirts reach past the required bands in between. The energy
then goes to the noise, or to its own band if one is fitted. Between two required
bands the cap adds nothing: their passband requirements already hold every other
gain to at most ``delta`` on their lines. ``delta`` is a strict cap; ``0.5`` was
too weak to stop a widening top band in tests.

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Python (default)
     - CLI flag
     - Meaning
   * - ``sub_raw_cap``
     - ``--sub-raw-cap``
     - subtide gain without the post-filter is at most this between and above the
       bands from the D2 lines (about 2 cpd) up

The subtide requirement controlled by ``eps`` applies to the post-filtered
subtide, and above about 2 cpd the post-filter response is negligible. A trend
flexible enough to take over the noise there (subtide gain near 1 between and
above the bands, with a collapsed noise variance) would still meet it; such a fit
has a high likelihood but fills long gaps badly. ``sub_raw_cap`` rules this out.
``0.1`` is about four times the largest value seen in sane fits.

For example:

.. code-block:: bash

   scha fit series.csv -o fit.yaml --bands D1-D8 --sacrificial D5-D8 --delta 0.02

The requirement report in ``fit.summary()`` lists the achieved minimum passband gains.
Very demanding requirements can be infeasible: a subtide passband reaching far above
the lowest tidal band cannot be met at realistic values of ``rho``, and a crossover
raised in one large step can land in a poor local optimum. Raise such requirements in
small steps, each started from the previous fit (``--start fit.yaml``).

Methods, fixed parameters and starting values
=============================================

``--method`` (``method=``) selects the estimator:

* ``constrained`` (default): maximum likelihood under the gain requirements.
* ``ml``: plain maximum likelihood, with the requirements only reported.
* ``em``: EM with ``rho`` held fixed; no requirements, and ``sigma2_kappa`` cannot be
  held fixed.

Parameters can be held fixed with ``--fix`` (repeatable) or ``fixed=``:

.. code-block:: bash

   scha fit series.csv -o fit.yaml --fix rho=0.985 --fix sigma2_kappa:D1=1e-10

The fixable parameters are ``rho``, ``sigma2_eps``, ``sigma2_zeta`` and the band
variances ``sigma2_kappa``. Starting values are chosen automatically from the
periodogram; use ``--start other_fit.yaml`` (``start=``) to start from a previous fit.

Configuration files
===================

The keys of ``--config`` are the keyword arguments of :func:`scha.cli.fit_file`
(``column``, ``freq``, ``reftime``, ``bands``, ``order``, ``method``,
``requirements``, ``fixed``, ``start``, ``maxiter``, ``workers``, ``decomposition``).
Command-line flags override the file. In YAML, write ``null`` for "no post-filter":

.. code-block:: yaml

   bands: D1-D6
   order: [2, 3]
   requirements:
     delta: 0.02
     post_filter: null
   fixed:
     rho: 0.985

Cross-validation
================

``scha crossval series.csv --config cv.yaml -o cv.csv`` scores a grid of ``rho`` and
``sigma2_zeta`` values by predicting withheld blocks of data. The config must list
``rho`` and ``sigma2_zeta`` values; the optional keys are ``bands``, ``order``,
``gap``, ``spacing``, ``first``, ``refit_folds``, ``requirements``, ``maxiter``,
``workers``, ``column``, ``freq`` and ``reftime`` (see :func:`scha.cli.crossval_file`).

Lower-level tools
=================

The pieces behind :func:`scha.fit.fit` are importable for research use:

* :func:`scha.mlfit.fit_ml`: constrained and unconstrained maximum likelihood.
* :mod:`scha.fastll`: numba filter for the likelihood (``scha_loglik``,
  ``scha_loglik_concentrated``), standardized innovations and smoothed states.
* :mod:`scha.ffbs`: reference Kalman filter, smoother and Carter-Kohn draw.
* :func:`scha.em_fit.scha_em`: EM estimation.
* :mod:`scha.gains`: closed-form component spectra and gains.
* :func:`scha.state_space.build_scha_state_space` and :class:`scha.params.SCHAParams`: the
  model matrices.

Internally the state is scaled so that cycles with ``rho`` near 1 remain well
conditioned; the transformation is exact.
