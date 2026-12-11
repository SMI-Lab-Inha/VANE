.. SPDX-License-Identifier: Apache-2.0

How to cite
===========

If you use VANE in academic work, please cite the article that describes its
azimuth-averaging methods (the treatment of the rotor-azimuth state, the
:math:`\operatorname{lcm}(N, B)` rule on the azimuth count, the interval-weighted mean
and the second-order estimate of the periodicity) together with the software release
you used. The repository's ``CITATION.cff`` file holds the citation metadata; GitHub
shows it under **Cite this repository**.

.. code-block:: bibtex

   @article{seo_azimuth_averaging_2026,
     author  = {Seo, Jae Hoon},
     title   = {Influence of Azimuth Averaging on the Linearised Modal Analysis of
                Floating Offshore Wind Turbines},
     journal = {Journal of Marine Science and Engineering},
     volume  = {14},
     number  = {21},
     pages   = {1990},
     year    = {2026},
     doi     = {10.3390/jmse14211990}
   }

.. code-block:: bibtex

   @software{seo_vane_2026,
     author    = {Seo, Jae Hoon},
     title     = {{VANE}: Visualization and Automated Natural-frequency Extraction},
     version   = {0.1.2},
     year      = {2026},
     url       = {https://github.com/SMI-Lab-Inha/VANE},
     license   = {Apache-2.0}
   }

Please also cite OpenFAST, which produces the linearizations VANE analyses, and the
methods you rely on; the :doc:`../theory/references` page lists them.
