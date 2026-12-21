.. SPDX-FileCopyrightText: 2026 European Centre for Medium-Range Weather Forecasts (ECMWF)
.. SPDX-License-Identifier: Apache-2.0

Using a Dask presets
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

The benchmark script (``tests/integration/dask_performance.py``) computes
annual :py:func:`Degree Days Exceedance Date <earthkit.climate.indicators.degree_days_exceedance_date>`
(DDED) from daily maximum temperature (see :ref:`the data source <benchmark-data-source>`).

The fixed-size Dask input has the following xarray representation.

.. code-block:: text

   <xarray.Dataset> Size: 579MB
   Dimensions:  (time: 10957, lat: 88, lon: 150)
   Coordinates:
     * time     (time) datetime64[ns] 88kB 2071-01-01 2071-01-02 ... 2100-12-31
     * lat      (lat) float64 704B 35.82 35.87 35.92 35.97 ... 40.07 40.12 40.17
     * lon      (lon) float64 1kB -7.475 -7.425 -7.375 ... -0.125 -0.075 -0.025
       height   float64 8B ...
   Data variables:
       tas      (time, lat, lon) float32 579MB dask.array<chunksize=(31, 88, 120), meta=np.ndarray>

The dataset occupies 551.8 MiB uncompressed. The 275.2 MiB NetCDF file
uses nominal storage chunks of ``(1000, 40, 40)`` in ``(time, lat, lon)`` order.
Both Dask layouts use one latitude chunk of 88 points and two longitude
chunks of 120 and 30 points. The fixed-size layout has 14 days in its final
time chunk, and the calendar-year layout has 365 or 366 days per time chunk.

The benchmark compares three configurations on a local Dask Distributed
cluster.

#. Fixed-size time chunks of 31 days by default, with Flox disabled.
#. The same fixed-size time chunks, with Flox enabled.
#. Calendar-year time chunks using xarray's ``TimeResampler("YS")``,
   with Flox enabled.

Each configuration runs with both the ``low-memory`` and ``high-memory``
presets, for six experiments. The benchmark's ``low-memory`` setup also
halves the configured worker count, rounding down and keeping at least
one worker, and uses one thread per worker.

.. _benchmark-data-source:

.. admonition:: Benchmark data source

   The benchmark loads the `ECMWF-hosted NetCDF sample`_ through
   ``earthkit-climate-sample`` using the key
   ``tasmax_ACCESS-CM2_ssp585_far_future``. The sample contains DeepESD-downscaled
   daily maximum temperature from the `ACCESS-CM2 model`_ under the CMIP6
   SSP5-8.5 scenario. The script renames ``tasmax`` to ``tas`` for the indicator.

.. _ECMWF-hosted NetCDF sample: https://sites.ecmwf.int/repository/earthkit-climate/tasmax_ACCESS-CM2_ssp585_far_future.nc
.. _ACCESS-CM2 model: https://docs.access-hive.org.au/models/access_models/access-cm/

The results below all use earthkit-climate for DDED and include writing the
result to a temporary NetCDF file in each timed repeat. The script can also
compute the result in memory. The task count comes from the indicator's Dask
graph before adding the write tasks. The memory columns report the maximum
and mean across repeats of the peak increase over each repeat's starting
resident memory, sampled across the benchmark process and its descendants.

Install the ``test-benchmark`` extra to run the script from the repository root.
NetCDF is the default output.

.. code-block:: bash

   python tests/integration/dask_performance.py --sink=netcdf

.. list-table:: DDED benchmark with NetCDF output
   :header-rows: 1

   * - Preset
     - Mode
     - Tasks
     - Mean time (s)
     - Median time (s)
     - Max peak increase (MiB)
     - Mean peak increase (MiB)
   * - ``high-memory``
     - Fixed-size chunks, Flox disabled
     - 19,962
     - 21.500
     - 21.678
     - 434.0
     - 206.9
   * - ``high-memory``
     - Fixed-size chunks, Flox enabled
     - 21,736
     - 24.097
     - 23.923
     - 104.7
     - 81.5
   * - ``high-memory``
     - Calendar-year chunks, Flox enabled
     - 3,008
     - 6.363
     - 6.368
     - 2,620.3
     - 2,523.7
   * - ``low-memory``
     - Fixed-size chunks, Flox disabled
     - 19,962
     - 29.909
     - 30.187
     - 104.5
     - 90.4
   * - ``low-memory``
     - Fixed-size chunks, Flox enabled
     - 21,736
     - 32.505
     - 32.386
     - 103.5
     - 46.7
   * - ``low-memory``
     - Calendar-year chunks, Flox enabled
     - 3,008
     - 7.276
     - 7.275
     - 1,349.9
     - 1,259.2

Results show that using TimeResampler significantly increases the memory usage, while making the computation much faster. The low memory preset helps to reduce the memory usage in this case, while increasing the mean time by only a 14%. Flox on its own does greatly reduce the memory usage whith a small mean time increase. Thus, it is advised to always use flox, and also TimeResampler, unless the memory available is small. In the latter case, TimeResampler can be avoided.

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
