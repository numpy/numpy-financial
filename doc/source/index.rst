
numpy-financial |version|
=========================

The `numpy-financial` package is a collection of elementary financial
functions.

NumPy `removed its financial functions <https://numpy.org/doc/stable/release/1.20.0-notes.html#financial-functions-removed>`_
in version 1.20.  This package provides their replacements.  See
`NEP-32 <https://numpy.org/neps/nep-0032-remove-financial-functions.html>`_
for more information.

The source code for this package is available at https://github.com/numpy/numpy-financial.

The importable name of the package is `numpy_financial`.  The recommended
alias is ``npf``.  For example, replace ``np.irr`` with ``npf.irr``:

>>> import numpy_financial as npf
>>> npf.irr([-250000, 100000, 150000, 200000, 250000, 300000])
0.5672303344358536

.. toctree::
   :hidden:
   :maxdepth: 4

   api
   dev/index


Index and Search
----------------

* :ref:`genindex`
* :ref:`search`
