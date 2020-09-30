Introduction
============
This page contains the current build status of libnd4j and nd4j-aurora (sa_aurora based on deeplearning4j-1.0.0-beta7) on Aurora using NCC 3.0.8.

**Note**: This page is maintained manually so may not always be up-to-date.


Debug build without optimizations or OpenMP
-------------------------------------------
### Build commands for libnd4j tests:
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j/libnd4j
git checkout sa_aurora
bash buildnativeoperations.sh -o aurora -b debug -j 100 -t -V
cd tests_cpu
../blasbuild/cpu/tests_cpu/layers_tests/runtests
```

Summary of test results excluding crashing tests:
```
[----------] Global test environment tear-down
[==========] 3557 tests from 132 test suites ran. (207469 ms total)
[  PASSED  ] 3556 tests.
[  FAILED  ] 1 test, listed below:
[  FAILED  ] GraphTests.Test_Minifier_3

 1 FAILED TEST
```

**Note**: The failing test is caused by minifier trying to use GCC instead of NCC.


List of tests crashing:
```
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_1
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_2
Illegal instruction
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_3
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_4
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_5
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_7
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_1
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_2
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_3
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_4
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_5
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_7
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_1
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_2
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_3
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_4
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_5
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_6
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_1
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_2
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_3
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_4
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_5
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_6
Segmentation fault
```


### Build commands for nd4j-aurora
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j
git checkout sa_aurora
mvn clean install -Dlibnd4j.aurora -Dlibnd4j.build=debug -Dmaven.test.skip
```

Sample execution of an example:
```
git clone https://github.com/KonduitAI/deeplearning4j-examples
cd deeplearning4j-examples/nd4j-ndarray-examples
mvn clean compile exec:java -Dexec.mainClass=org.nd4j.examples.quickstart.Nd4jEx1_INDArrayBasics -Dnd4j.backend=nd4j-aurora
```

Currently tested working examples:
 * Everything from nd4j-ndarray-examples outputs correct results except:
   - Nd4jEx13_Serialization and NumpyCheatSheat (because serialization is currently not supported)
 * LeNetMNIST from dl4j-examples runs correctly


Release build with optimizations and OpenMP
-------------------------------------------
### Build commands for libnd4j tests
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j/libnd4j
git checkout sa_aurora
bash buildnativeoperations.sh -o aurora -b release -j 100 -t -V
cd tests_cpu
export OMP_NUM_THREADS=1
../blasbuild/cpu/tests_cpu/layers_tests/runtests
```

Summary of test results excluding crashing tests:
```
[----------] Global test environment tear-down
[==========] 3555 tests from 132 test suites ran. (54549 ms total)
[  PASSED  ] 3552 tests.
[  FAILED  ] 3 tests, listed below:
[  FAILED  ] DeclarableOpsTests1.OneHotTests_7
[  FAILED  ] DeclarableOpsTests10.FakeQuantWithMinMaxVars_Test_4
[  FAILED  ] GraphTests.Test_Minifier_3
```

**Note**: libnd4j currently run 1000x more slowly when OpenMP is enabled because of this issue:
 * https://github.com/SkymindIO/deeplearning4j-nec-aurora/issues/51#issuecomment-531417812

libnd4j now uses threads independently from OpenMP, thus no longer shared with BLAS or VEDNN anymore.
Until this is fixed, that is why we have to disable OpenMP by setting `OMP_NUM_THREADS=1`.


Files that crash NCC with optimizations enabled (terminates with SIGSEGV):
 * libnd4j/include/loops/cpu/compilation_units/reduce_float_0.cpp
 * libnd4j/include/loops/cpu/compilation_units/reduce_float_3.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p0.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p1.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p2.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p3.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p4.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p5.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p6.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p8.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p9.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p10.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p11.cpp
 * libnd4j/include/loops/cpu/compilation_units/broadcast_p12.cpp


List of tests crashing:
```
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_1
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_2
Illegal instruction
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_3
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_4
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_5
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_rgb_to_yuv_7
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_1
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_2
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_3
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_4
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_5
Segmentation fault
[ RUN      ] DeclarableOpsTests15.test_yuv_to_rgb_7
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_1
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_2
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_3
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_4
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_5
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_rgb_to_hsv_6
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_1
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_2
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_3
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_4
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_5
Segmentation fault
[ RUN      ] DeclarableOpsTests16.test_hsv_to_rgb_6
Segmentation fault
[ RUN      ] DeclarableOpsTests19.test_threshold_encode_decode_2
Unable to grow stack
Aborted
[ RUN      ] OneOffTests.test_assert_scalar_float32_2
Bus error
```

