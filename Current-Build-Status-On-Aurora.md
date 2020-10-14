Introduction
============
This page contains the current build status of libnd4j and nd4j-aurora (qwr_sa_aurora_rb based on deeplearning4j-1.0.0-beta7) on Aurora using NCC 3.0.8.

**Note**: This page is maintained manually so may not always be up-to-date.


Debug build without optimizations or OpenMP
-------------------------------------------
### Build commands for libnd4j tests:
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j/libnd4j
git checkout qwr_sa_aurora_rb
bash buildnativeoperations.sh -o aurora -b debug -j 100 -t -V
cd tests_cpu
export OMP_NUM_THREADS=1
../blasbuild/aurora/tests_cpu/layers_tests/runtests
```

Summary of test results excluding crashing tests:
```
[----------] Global test environment tear-down
[==========] 3589 tests from 132 test cases ran. (204232 ms total)
[  PASSED  ] 3588 tests.
[  FAILED  ] 1 test, listed below:
[  FAILED  ] GraphTests.Test_Minifier_3

 1 FAILED TEST
```

**Note**: The failing test is caused by minifier trying to use GCC instead of NCC.


List of tests crashing:
```
[ RUN      ] DeclarableOpsTests19.test_threshold_encode_decode_2
Unable to grow stack
Aborted
```


### Build commands for nd4j-aurora
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j
git checkout qwr_sa_aurora_rb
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
git checkout qwr_sa_aurora_rb
bash buildnativeoperations.sh -o aurora -b release -j 100 -t -V
cd tests_cpu
../blasbuild/aurora/tests_cpu/layers_tests/runtests
```

Summary of test results excluding crashing tests:
```
[----------] Global test environment tear-down
[==========] 3589 tests from 132 test cases ran. (69107 ms total)
[  PASSED  ] 3577 tests.
[  FAILED  ] 12 tests, listed below:
[  FAILED  ] DeclarableOpsTests1.OneHotTests_7
[  FAILED  ] DeclarableOpsTests10.FakeQuantWithMinMaxVars_Test_4
[  FAILED  ] DeclarableOpsTests15.Pow_BP_Test11
[  FAILED  ] GraphTests.Test_Minifier_3
[  FAILED  ] RNGTests.Test_Uniform_2
[  FAILED  ] RNGTests.Test_Bernoulli_2
[  FAILED  ] RNGTests.Test_ExponentialDistribution_1
[  FAILED  ] RNGTests.Test_ExponentialDistribution_1_SGA
[  FAILED  ] RNGTests.Test_ExponentialDistribution_2_SGA
[  FAILED  ] RNGTests.Test_ExponentialDistribution_3_SGA
[  FAILED  ] RNGTests.Test_ExponentialDistribution_2
[  FAILED  ] RNGTests.Test_Uniform_4

 12 FAILED TEST
```


List of tests crashing:
```
[ RUN      ] DeclarableOpsTests19.test_threshold_encode_decode_2
Unable to grow stack
Unable to grow stack
Unable to grow stack
Unable to grow stack
Unable to grow stack
Aborted
```


### Build commands for nd4j-aurora
```
git clone https://github.com/KonduitAI/deeplearning4j
cd deeplearning4j
git checkout qwr_sa_aurora_rb
mvn clean install -Dlibnd4j.aurora -Dlibnd4j.build=release -Dmaven.test.skip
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

