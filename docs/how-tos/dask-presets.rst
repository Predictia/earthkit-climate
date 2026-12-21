.. SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
.. SPDX-License-Identifier: Apache-2.0

Using Dask presets
====================================

``earthkit-climate`` uses xarray to handle array-based data. Although optional, xarray is commonly
used together with Dask, a library that enables computations to be distributed and datasets larger
than available memory to be processed. This is a common use case in climate science,
particularly as spatial resolution increases and datasets grow larger. However, the default dask
configuration very often increases the memory pressure excessively until the process is killed by the
Out Of Memory daemon.

To support processing large datasets with limited resources, earthkit-climate provides
Dask a low-memory configuration preset, and also a high-memory preset for the opposite case.
These presets require the `Dask Distributed <https://distributed.dask.org/en/stable/>`_ backend,
which provides more configuration options than the default scheduler. To run a Dask Distributed
cluster, install the optional dependency:

.. code-block:: bash

   pip install "earthkit-climate[distributed]"

Available presets
-----------------

``high-memory``
   Keeps Dask's default memory-management behaviour and sets the administrative
   tick limit to 30 seconds.

``low-memory``
   Starts spilling data earlier, pauses workers before memory is exhausted,
   and reduces scheduler worker saturation.

See the :ref:`preset definitions <dask-preset-definitions>` for the full configuration.

Apply a preset
--------------

Enter the preset context before creating the cluster so that worker processes
inherit its environment variables:

.. code-block:: python

   import earthkit.climate as ekc
   from distributed import Client, LocalCluster

   with ekc.dask.preset("low-memory"):
       with LocalCluster(
           n_workers=2,
           threads_per_worker=1,
           memory_limit="4 GiB",
       ) as cluster, Client(cluster) as client:
           sdii = ekc.indicators.daily_pr_intensity(
               precip_data.chunk({"time": 31})
           ).compute()

The context applies the preset to the current Dask configuration and restores
both the configuration and environment variables when it exits.

Size the cluster
----------------

The presets configure Dask's scheduler and worker memory-management behaviour,
but they do not size the cluster. The number of workers, the number of threads
per worker, and the per-worker memory limit also affect task concurrency and
peak memory pressure. For memory-constrained workloads, start with fewer
workers and one thread per worker, then adjust these values to the available
resources and workload.

Understanding what is going on
------------------------------
Dask is not simple, and understanding how dask is processing your data and the bottlenecks it may be hitting can be difficult. Here we provide a more detailed explanation of what are the challenges when setting up dask and what these presets are doing.

Dask divides a workflow into several smaller tasks which form a dependency graph.  A task can run once its inputs are available, and the scheduler generally favors advancing work already underway. These tasks are sent to the workers, which have several threads and processes available for running them. Workers retain completed results as long as a downstream task or client still needs them. Root-task queuing limits how much new work gets dispatched at the entrance to the graph, this is precisely what is controlled by the scheduler worker saturation parameter. There are two common places for a bottleneck to form.

* Inside the graph. A rechunk or reduction may need several upstream chunks before it can produce one downstream chunk. Some inputs can finish quickly and sit on workers while the slowest input is still being read, transferred, or computed. A rechunk that changes both time and spatial boundaries can create many such dependencies at once.

* At the output. Workers may finish indicator chunks faster than the destination can encode, compress, and write them. A serialized writer, a shared-filesystem bottleneck, or slow object-store requests can all reduce the rate at which completed chunks are released. If computation produces 400 MiB/s and the write stage consumes 200 MiB/s, the unwritten backlog grows by roughly 200 MiB/s while those rates persist, measured in the same units. Adding workers can make the backlog grow faster if write throughput stays flat.

At the output. Workers may finish indicator chunks faster than the destination can encode, compress, and write them. A serialized writer, a shared-filesystem bottleneck, or slow object-store requests can all reduce the rate at which completed chunks are released. If computation produces 400 MiB/s and the write stage consumes 200 MiB/s, the unwritten backlog grows by roughly 200 MiB/s while those rates persist, measured in the same units. Adding workers can make the backlog grow faster if write throughput stays flat.

Important I/O considerations
----------------------------

The dask tasks typically include the I/O, this is, the read and write actions from the disk or the network. As the climate data is often stored in chunks (netCDF, zarr) or messages (GRIB2), the number of reads and writes can be very large, making the graph size grow a lot. They also include compression, which increases the CPU load. The shape of the chunks of data in the I/O can dramatically influence the time it takes to compute a workflow, even with a lot of computational resources available.

Even if input storage chunks and Dask chunks serve different purposes. The storage format determines what must be fetched and decoded. The Dask chunk determines how much array data a task handles at once. For chunked NetCDF4/HDF5 or Zarr, it usually makes sense to align Dask chunk boundaries with storage chunk boundaries and, where useful, group several whole storage chunks into one Dask chunk. If two Dask tasks each touch part of the same compressed storage chunk, both may have to fetch and decode it. Grouping whole storage chunks reduces Dask task overhead and avoids splitting a storage chunk across tasks. The number of storage requests still depends on how those chunks are laid out physically. It is also important to consider than, even if the I/O bandwith is large, often the reads and writes suffer from latency (when they go through a network). This is often the case in HPC clusters or S3 object storages. Concurrency can mitigate this latency, but dependent requests, a serialized writer, or a cap on outstanding requests can put them directly on the critical path. For example it is well known that netCDF/HDF5 libraries do not support concurrent writes. Thus, we encourage using Zarr whenever possible, especially if the volume of data is large.

Benchmark results
-----------------

The benchmark script (``tests/integration/dask_performance.py``) uses daily
maximum temperature to compute two annual indicators.

* :py:func:`Degree Days Exceedance Date <earthkit.climate.indicators.degree_days_exceedance_date>`
  (DDED) finds the first day of the year when accumulated degree days cross a
  threshold. The benchmark passes daily maximum temperature as ``tas`` so both
  indicators use the same temperature input.
* :py:func:`TX90P <earthkit.climate.indicators.tx90p>` counts days when maximum
  temperature exceeds the historical 90th percentile for that day of the year.
  The script calculates the percentile from 1971–2000 using a rolling five-day
  window. It computes the threshold once before timing and uses Dask to expand
  it to daily dates during each run.

The temperature input contains 10,957 days (2071–2100) on an 88 × 150 grid and
occupies 551.8 MiB uncompressed. The NetCDF file uses nominal storage chunks of
``(1000, 40, 40)`` in time, latitude, longitude order. The benchmark runs each
indicator with four Dask chunk layouts. Lasagna chunks favour reading spatial
maps over short periods. Spaghetti chunks favour reading long time series for
small regions. See the `UKCEH gridded-data chunking guide`_ for the terminology.

* **Lasagna** spans the full 88 × 150 grid and uses 31 days per chunk by default,
  with 14 days in the last chunk.
* **Calendar-year lasagna** also spans the full grid. It uses xarray's
  ``TimeResampler("YS")`` to align each 365- or 366-day chunk with an annual
  indicator period.
* **Spaghetti** holds the full time axis in each chunk and splits the grid into
  tiles of up to 25 × 25 cells. A full tile holds about 26 MiB of raw
  temperature data.
* **Ravioli** chunks all three axes. Each chunk covers up to 90 days and
  80 × 80 grid cells. A full chunk holds about 2.2 MiB of raw temperature
  data.

.. _UKCEH gridded-data chunking guide: https://github.com/NERC-CEH/fdri-gridded-notebooks#explanation-why-there-are-temporal-and-spatial-versions-optimised-to-support-uses-cases-such-as-mapping-and-grid-and-catchment-area-extraction

.. _benchmark-data-source:

.. admonition:: Benchmark data source

   The benchmark loads the `ECMWF-hosted NetCDF sample`_ through
   ``earthkit-climate-sample`` using the key
   ``tasmax_ACCESS-CM2_ssp585_far_future``. The sample contains DeepESD-downscaled
   daily maximum temperature from the `ACCESS-CM2 model`_ under the CMIP6
   SSP5-8.5 scenario. TX90P also uses
   ``tasmax_ACCESS-CM2_historical_reference`` for the percentile threshold.

.. _ECMWF-hosted NetCDF sample: https://sites.ecmwf.int/repository/earthkit-climate/tasmax_ACCESS-CM2_ssp585_far_future.nc
.. _ACCESS-CM2 model: https://docs.access-hive.org.au/models/access_models/access-cm/

The table shows one timed repeat per configuration. Ravioli was measured in a
separate run restricted to that layout. Both runs used the same cluster
settings and local copies of the sample files. The benchmark ran on an Intel
Core i5-13400 machine with 30 GiB of RAM, using Dask 2026.7.0, xarray 2026.4.0,
and xclim 1.0.1. Both presets
used one thread per worker and the benchmark's default setting of no per-worker
memory limit. The ``high-memory`` preset ran with four workers and
``low-memory`` ran with two. The timings include writing each result to a
temporary NetCDF file. The task counts describe the indicator graph before
adding write tasks. Peak memory is the highest sampled increase in resident
memory over the start of the repeat, summed across the benchmark process and
its descendants.

Install the ``test-benchmark`` extra, then run the benchmark from the repository
root. Omit ``--n_repeats=1`` to use the default three repeats.

.. code-block:: bash

   python tests/integration/dask_performance.py --sink=netcdf --n_repeats=1

Use ``--modes=Ravioli`` to reproduce the Ravioli-only run.

.. list-table:: Annual indicator benchmarks with NetCDF output
   :header-rows: 1

   * - Preset
     - Indicator
     - Chunk layout
     - Tasks
     - Time (s)
     - Peak memory increase (MiB)
   * - ``high-memory``
     - DDED
     - Lasagna
     - 11,438
     - 63.713
     - 405.8
   * - ``high-memory``
     - DDED
     - Calendar-year lasagna
     - 1,567
     - 5.279
     - 2,848.1
   * - ``high-memory``
     - DDED
     - Spaghetti
     - 24,427
     - 30.398
     - 530.5
   * - ``high-memory``
     - DDED
     - Ravioli
     - 17,914
     - 18.075
     - 324.1
   * - ``high-memory``
     - TX90P
     - Lasagna
     - 7,845
     - 63.821
     - 409.1
   * - ``high-memory``
     - TX90P
     - Calendar-year lasagna
     - 1,372
     - 4.077
     - 3,247.5
   * - ``high-memory``
     - TX90P
     - Spaghetti
     - 13,311
     - 19.493
     - 368.8
   * - ``high-memory``
     - TX90P
     - Ravioli
     - 12,176
     - 15.043
     - 921.6
   * - ``low-memory``
     - DDED
     - Lasagna
     - 11,438
     - 66.369
     - 79.2
   * - ``low-memory``
     - DDED
     - Calendar-year lasagna
     - 1,567
     - 5.773
     - 1,281.1
   * - ``low-memory``
     - DDED
     - Spaghetti
     - 24,427
     - 31.524
     - 144.2
   * - ``low-memory``
     - DDED
     - Ravioli
     - 17,914
     - 25.464
     - 28.6
   * - ``low-memory``
     - TX90P
     - Lasagna
     - 7,845
     - 63.570
     - 463.6
   * - ``low-memory``
     - TX90P
     - Calendar-year lasagna
     - 1,372
     - 3.819
     - 2,486.3
   * - ``low-memory``
     - TX90P
     - Spaghetti
     - 13,311
     - 18.440
     - 224.1
   * - ``low-memory``
     - TX90P
     - Ravioli
     - 12,176
     - 20.963
     - 895.1

Why the indicators respond differently
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

DDED computes an ordered cumulative sum within each year and looks for the
first threshold crossing. With 31-day Lasagna chunks, the cumulative sum has
dependencies across the chunks that cover a year. TX90P compares each day
independently against its day-of-year threshold and then sums the exceedances.
Partial counts can be combined across chunks. Calendar-year lasagna keeps each
year in one input chunk for both indicators, reducing the work needed to
combine data across time chunks. TX90P's daily threshold array adds
intermediate data alongside the temperature and comparison arrays.

Calendar-year lasagna had the smallest task graphs and the highest measured
peak memory increases. It took about 4–6 seconds, roughly 12 times as fast as
31-day Lasagna for DDED and 16 times as fast for TX90P.

Spaghetti has 24 spatial tiles. Each tile contains all the data needed for
each year. DDED computes the cumulative sum and first crossing separately for
each tile and year. TX90P can compare temperatures across the tile and
aggregate the result by year. The Spaghetti graph had 24,427 tasks for DDED
and 13,311 for TX90P. With Spaghetti, TX90P finished sooner than DDED under
both presets.

Ravioli used fewer tasks than Spaghetti for both indicators. DDED took
19–41% less time with Ravioli across the two presets. For TX90P, Ravioli took
23% less time with ``high-memory`` and 14% more time with ``low-memory``.
TX90P had a larger measured peak memory increase with Ravioli than with
Spaghetti under both presets.

The timings include reading and writing data. Each 31-day Lasagna slab
overlaps the same 1,000-day storage chunks as many neighbouring slabs.
Calendar-year lasagna reads the grid in fewer, larger slabs. Spaghetti's
25-cell boundaries cut across the file's 40-cell storage tiles, so adjacent
tasks can read parts of the same storage chunk. Ravioli's 80-cell spatial
boundaries align with the 40-cell storage tiles. Its 90-day time boundaries
split many years and storage chunks. Spaghetti ran faster than 31-day
Lasagna for both indicators, with larger task graphs. The full runtime
reflects how chunks access the file as well as the graph's work.

.. seealso::

   * :doc:`../concepts/scalability_performance` covers chunking, rechunking, and worker memory management for large datasets.

References
----------

.. _dask-preset-definitions:

Both presets are defined in :data:`earthkit.climate.dask.PRESETS`:

.. literalinclude:: ../../src/earthkit/climate/dask.py
   :language: python
   :start-at: PRESETS:
   :end-before: """Named Dask configuration presets
