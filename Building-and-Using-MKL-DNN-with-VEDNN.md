Introduction
============
NEC maintains its own version of MKL-DNN based on their optimized routines in VEDNN:
 * https://github.com/necla-ml/gen-dnn


Build Instructions
==================
On a machine where NCC is available on CentOS 7, installation is quite straightforward:
```bash
$ git clone https://github.com/necla-ml/gen-dnn
$ cd gen-dnn
$ sed -i '/get_filename_component(_compRoot ${_compRoot} DIRECTORY)/d' cmake/ve.cmake
$ sudo ln -s /usr/bin/cmake3 /usr/local/bin/cmake
$ tar xvfz vednnx.tar.gz
$ tar xvfz vejit.tar.gz
$ export PATH=/opt/nec/ve/bin:$PATH
$ export NLC_BASE=/opt/nec/ve/nlc/2.0.0
$ export CC=ncc
$ export CXX=nc++
$ ./build.sh -ajq
```

After a successful build without compiler crash, this will install the library in a subdirectory named `install-vej`, which we can use subsequently when building libnd4j, for example, this way:
```bash
$ git clone https://github.com/SkymindIO/nec-aurora/
$ cd nec-aurora/libnd4j
$ git checkout nec-master
$ MKLDNN_PATH=/path/to/install-vej/ bash buildnativeoperations.sh -o aurora -b release -t -j 48 -V
```


Benchmarks
==========
This version of MKL-DNN comes with optimized kernels only for convolution operations, so it makes sense to look only at those. Below are results obtained for a single Aurora device and the host CPU. Although some of the operations on Aurora achieve almost 4000 "gigaops", the performance falls short of that for almost all the other operations. On average, it is slower than the host CPU, which almost always performs above 2000 "gigaops" (the last value on each line).

We can run the standard set of forward convolutions with this [`benchdnn`](https://github.com/intel/mkl-dnn/tree/master/tests/benchdnn) tool command, followed below by its typical optimal output, with and without JIT (that is, a version built with `./build.sh -aq` without VEDENN forced to fall back on the GEMM implementation):
```bash
$ OMP_NUM_THREADS=8 build-vej/tests/benchdnn/benchdnn --conv --mode=PERF --cfg=f32 --dir=FWD_B --batch=build-vej/tests/benchdnn/inputs/conv_all
benchdnn --conv --mode=PERF -v0 ... init omp_max_thr=8  ve_conv init [/home/samuel/projects/gen-dnn/src/vanilla/vednnx_convolution.hpp:77] this->set_default_params() == status::success
 skip-convolution:ve-fwd:nchw
 skip-convolution:ve-bwd:nchw
 skip-convolution:ve-bww:nchw
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:ncdhw fwei:goidhw fbia:x fdst:ncdhw,alg:convolution_direct,mb1_g1ic256oc512_id10od8kd3sd1dd0pd0_ih11oh9kh3sh1dh0ph0_iw11ow9kw3sw1dw0pw0
perf,"3d_unet:conv_8",mb1ic256id10ih11iw11oc512od8oh9ow9kd3kh3kw3n"3d_unet:conv_8",4.58647,0,8.56104,535.738,8.57266,535.012
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g1ic3oc96_ih227oh55kh11sh4dh0ph0_iw227ow55kw11sw4dw0pw0

 *** NEW FMTS for ve-fwd:nchw *** src nchw,  wei|bia goihw,  dst nchw
 _vednnx_conv( src         memory_desc=memory,4,f32,nchw,dims=dims:{256,3,227,227}
          , weight/bias memory_desc=memory,5,f32,goihw,dims=dims:{1,96,3,11,11}
          , dst         memory_desc=memory,4,f32,nchw,dims=dims:{256,96,55,55}
perf,"alexnet:conv1",mb256ic3ih227oc96oh55kh11sh4n"alexnet:conv1",53.9726,0,62.5,863.561,62.6195,861.913
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic96oc256_ih27oh27kh5sh1dh0ph2_iw27ow27kw5sw1dw0pw2
perf,"alexnet:conv2",g2mb256ic96ih27oc256oh27kh5ph2n"alexnet:conv2",104.696,0,56.27,1860.6,56.2735,1860.49
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g1ic256oc384_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv3",mb256ic256ih13oc384oh13kh3ph1n"alexnet:conv3",68.904,0,26.3628,2613.68,26.3719,2612.78
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic384oc384_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv4",g2mb256ic384ih13oc384oh13kh3ph1n"alexnet:conv4",51.678,0,19.8611,2601.97,19.873,2600.41
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic384oc256_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv5",g2mb256ic384ih13oc256oh13kh3ph1n"alexnet:conv5",34.452,0,13.311,2588.23,13.3209,2586.31
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic3oc64_ih224oh224kh3sh1dh0ph1_iw224ow224kw3sw1dw0pw1
perf,"vgg_19:conv1_1",mb64ic3ih224oc64oh224kh3ph1n"vgg_19:conv1_1",11.0322,0,4.35693,2532.09,4.36645,2526.58
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic64oc64_ih224oh224kh3sh1dh0ph1_iw224ow224kw3sw1dw0pw1
perf,"vgg_19:conv1_2",mb64ic64ih224oc64oh224kh3ph1n"vgg_19:conv1_2",235.353,0,61.877,3803.56,61.9274,3800.46
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic64oc128_ih112oh112kh3sh1dh0ph1_iw112ow112kw3sw1dw0pw1
perf,"vgg_19:conv2_1",mb64ic64ih112oc128oh112kh3ph1n"vgg_19:conv2_1",116.975,0,30.7769,3800.74,30.8092,3796.76
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic128oc128_ih112oh112kh3sh1dh0ph1_iw112ow112kw3sw1dw0pw1
perf,"vgg_19:conv2_2",mb64ic128ih112oc128oh112kh3ph1n"vgg_19:conv2_2",233.95,0,59.2549,3948.2,59.3197,3943.88
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic128oc256_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"vgg_19:conv3_1",mb64ic128ih56oc256oh56kh3ph1n"vgg_19:conv3_1",115.578,0,31.6689,3649.58,31.7202,3643.68
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic256oc256_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"vgg_19:conv3_2",mb64ic256ih56oc256oh56kh3ph1n"vgg_19:conv3_2",231.156,0,64.261,3597.15,64.422,3588.16
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic256oc512_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"vgg_19:conv4_1",mb64ic256ih28oc512oh28kh3ph1n"vgg_19:conv4_1",112.81,0,36.8489,3061.42,36.8579,3060.68
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic512oc512_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"vgg_19:conv4_2",mb64ic512ih28oc512oh28kh3ph1n"vgg_19:conv4_2",225.62,0,77.2271,2921.52,77.2556,2920.44
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic512oc512_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"vgg_19:conv5_1",mb64ic512ih14oc512oh14kh3ph1n"vgg_19:conv5_1",53.6871,0,18.0151,2980.11,18.0288,2977.85
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"resnet_50:conv1",mb50ic3ih224oc64oh112kh7sh2ph3n"resnet_50:conv1",11.6215,0,25.6599,452.903,25.6825,452.504
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc256_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2a_branch1",mb50ic64ih56oc256oh56kh1n"resnet_50:res2a_branch1",5.13802,0,1.62085,3169.96,1.62942,3153.29
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2a_branch2a",mb50ic64ih56oc64oh56kh1n"resnet_50:res2a_branch2a",1.28451,0,0.468018,2744.57,0.47616,2697.64
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"resnet_50:res2a_branch2b",mb50ic64ih56oc64oh56kh3ph1n"resnet_50:res2a_branch2b",11.2869,0,3.4939,3230.47,3.50855,3216.98
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2b_branch2a",mb50ic256ih56oc64oh56kh1n"resnet_50:res2b_branch2a",5.13802,0,1.85718,2766.58,1.89016,2718.3
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc512_ih56oh28kh1sh2dh0ph0_iw56ow28kw1sw2dw0pw0
perf,"resnet_50:res3a_branch1",mb50ic256ih56oc512oh28kh1sh2n"resnet_50:res3a_branch1",10.276,0,21.7629,472.181,21.7927,471.536
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc128_ih56oh28kh1sh2dh0ph0_iw56ow28kw1sw2dw0pw0
perf,"resnet_50:res3a_branch2a",mb50ic256ih56oc128oh28kh1sh2n"resnet_50:res3a_branch2a",2.56901,0,5.68896,451.578,5.71317,449.665
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic128oc128_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"resnet_50:res3a_branch2b",mb50ic128ih28oc128oh28kh3ph1n"resnet_50:res3a_branch2b",11.0166,0,4.11816,2675.12,4.1232,2671.86
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic128oc512_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"resnet_50:res3a_branch2c",mb50ic128ih28oc512oh28kh1n"resnet_50:res3a_branch2c",5.13802,0,1.86792,2750.67,1.87261,2743.77
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"resnet_50:res3b_branch2a",mb50ic512ih28oc128oh28kh1n"resnet_50:res3b_branch2a",5.13802,0,1.9458,2640.57,1.96311,2617.28
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc1024_ih28oh14kh1sh2dh0ph0_iw28ow14kw1sw2dw0pw0
perf,"resnet_50:res4a_branch1",mb50ic512ih28oc1024oh14kh1sh2n"resnet_50:res4a_branch1",10.276,0,16.854,609.709,16.9606,605.876
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc256_ih28oh14kh1sh2dh0ph0_iw28ow14kw1sw2dw0pw0
perf,"resnet_50:res4a_branch2a",mb50ic512ih28oc256oh14kh1sh2n"resnet_50:res4a_branch2a",2.56901,0,4.51196,569.378,4.54775,564.898
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"resnet_50:res4a_branch2b",mb50ic256ih14oc256oh14kh3ph1n"resnet_50:res4a_branch2b",10.4858,0,3.9729,2639.32,3.97877,2635.43
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc1024_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"resnet_50:res4a_branch2c",mb50ic256ih14oc1024oh14kh1n"resnet_50:res4a_branch2c",5.13802,0,1.92285,2672.08,1.9271,2666.19
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc256_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"resnet_50:res4b_branch2a",mb50ic1024ih14oc256oh14kh1n"resnet_50:res4b_branch2a",5.13802,0,2.17578,2361.46,2.18149,2355.28
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc2048_ih14oh7kh1sh2dh0ph0_iw14ow7kw1sw2dw0pw0
perf,"resnet_50:res5a_branch1",mb50ic1024ih14oc2048oh7kh1sh2n"resnet_50:res5a_branch1",10.276,0,45.199,227.351,45.2284,227.203
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc512_ih14oh7kh1sh2dh0ph0_iw14ow7kw1sw2dw0pw0
perf,"resnet_50:res5a_branch2a",mb50ic1024ih14oc512oh7kh1sh2n"resnet_50:res5a_branch2a",2.56901,0,11.4529,224.311,11.4699,223.978
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc512_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"resnet_50:res5a_branch2b",mb50ic512ih7oc512oh7kh3ph1n"resnet_50:res5a_branch2b",9.4634,0,15.1279,625.558,15.1383,625.129
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc2048_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"resnet_50:res5a_branch2c",mb50ic512ih7oc2048oh7kh1n"resnet_50:res5a_branch2c",5.13802,0,7.03784,730.057,7.04458,729.358
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic2048oc512_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"resnet_50:res5b_branch2a",mb50ic2048ih7oc512oh7kh1n"resnet_50:res5b_branch2a",5.13802,0,28.1079,182.796,28.1218,182.706
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"googlenet_v1:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v1:conv1/7x7_s2",22.3132,0,42.2971,527.534,42.3269,527.163
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"googlenet_v1:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v1:conv2/3x3_reduce",2.46625,0,0.795898,3098.7,0.806794,3056.85
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc192_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"googlenet_v1:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v1:conv2/3x3",65.0128,0,17.6091,3691.99,17.6394,3685.65
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v1:inception_3a/1x1",1.84969,0,0.663086,2789.51,0.674548,2742.12
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc96_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/3x3_reduce",mb96ic192ih28oc96oh28kh1n"googlenet_v1:inception_3a/3x3_reduce",2.77453,0,0.947021,2929.75,0.956632,2900.31
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc128_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v1:inception_3a/3x3",mb96ic96ih28oc128oh28kh3ph1n"googlenet_v1:inception_3a/3x3",15.8639,0,5.323,2980.26,5.32718,2977.92
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc16_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/5x5_reduce",mb96ic192ih28oc16oh28kh1n"googlenet_v1:inception_3a/5x5_reduce",0.462422,0,0.224854,2056.55,0.231497,1997.53
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic16oc32_ih28oh28kh5sh1dh0ph2_iw28ow28kw5sw1dw0pw2
perf,"googlenet_v1:inception_3a/5x5",mb96ic16ih28oc32oh28kh5ph2n"googlenet_v1:inception_3a/5x5",1.76515,0,0.86792,2033.77,0.870457,2027.84
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v1:inception_3a/pool_proj",0.924844,0,0.366943,2520.4,0.374279,2471
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/1x1",mb96ic256ih28oc128oh28kh1n"googlenet_v1:inception_3b/1x1",4.9325,0,1.65015,2989.13,1.67109,2951.66
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v1:inception_3b/3x3",mb96ic128ih28oc192oh28kh3ph1n"googlenet_v1:inception_3b/3x3",31.7278,0,10.489,3024.86,10.4982,3022.21
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/5x5_reduce",mb96ic256ih28oc32oh28kh1n"googlenet_v1:inception_3b/5x5_reduce",1.23313,0,0.478027,2579.61,0.503824,2447.53
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc96_ih28oh28kh5sh1dh0ph2_iw28ow28kw5sw1dw0pw2
perf,"googlenet_v1:inception_3b/5x5",mb96ic32ih28oc96oh28kh5ph2n"googlenet_v1:inception_3b/5x5",10.5909,0,4.93799,2144.78,4.94466,2141.88
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/pool_proj",mb96ic256ih28oc64oh28kh1n"googlenet_v1:inception_3b/pool_proj",2.46625,0,0.890869,2768.36,0.909244,2712.42
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc192_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/1x1",mb96ic480ih14oc192oh14kh1n"googlenet_v1:inception_4a/1x1",3.46817,0,1.12183,3091.54,1.13011,3068.87
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc96_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/3x3_reduce",mb96ic480ih14oc96oh14kh1n"googlenet_v1:inception_4a/3x3_reduce",1.73408,0,0.584961,2964.44,0.592401,2927.21
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc208_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4a/3x3",mb96ic96ih14oc208oh14kh3ph1n"googlenet_v1:inception_4a/3x3",6.13417,0,2.14282,2862.66,2.14633,2857.98
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc16_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/5x5_reduce",mb96ic480ih14oc16oh14kh1n"googlenet_v1:inception_4a/5x5_reduce",0.289014,0,0.160889,1796.36,0.168776,1712.41
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic16oc48_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4a/5x5",mb96ic16ih14oc48oh14kh5ph2n"googlenet_v1:inception_4a/5x5",0.60398,0,0.36084,1673.82,0.363374,1662.14
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/pool_proj",mb96ic480ih14oc64oh14kh1n"googlenet_v1:inception_4a/pool_proj",1.15606,0,0.409912,2820.25,0.418289,2763.77
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v1:loss1/conv",mb96ic512ih4oc128oh4kh1n"googlenet_v1:loss1/conv",0.201327,0,0.756836,266.011,0.758925,265.279
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/1x1",mb96ic512ih14oc160oh14kh1n"googlenet_v1:inception_4b/1x1",3.08281,0,1.0061,3064.11,1.0104,3051.07
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc112_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/3x3_reduce",mb96ic512ih14oc112oh14kh1n"googlenet_v1:inception_4b/3x3_reduce",2.15797,0,0.719971,2997.3,0.730538,2953.94
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic112oc224_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4b/3x3",mb96ic112ih14oc224oh14kh3ph1n"googlenet_v1:inception_4b/3x3",7.70703,0,2.71606,2837.57,2.71939,2834.11
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc24_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/5x5_reduce",mb96ic512ih14oc24oh14kh1n"googlenet_v1:inception_4b/5x5_reduce",0.462422,0,0.238037,1942.65,0.247223,1870.47
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic24oc64_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4b/5x5",mb96ic24ih14oc64oh14kh5ph2n"googlenet_v1:inception_4b/5x5",1.20796,0,0.666992,1811.06,0.669164,1805.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/pool_proj",mb96ic512ih14oc64oh14kh1n"googlenet_v1:inception_4b/pool_proj",1.23313,0,0.444824,2772.16,0.456175,2703.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4c/1x1",mb96ic512ih14oc128oh14kh1n"googlenet_v1:inception_4c/1x1",2.46625,0,0.812988,3033.56,0.821814,3000.99
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4c/3x3",mb96ic128ih14oc256oh14kh3ph1n"googlenet_v1:inception_4c/3x3",10.0663,0,3.44507,2921.95,3.4496,2918.11
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc144_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4d/3x3_reduce",mb96ic512ih14oc144oh14kh1n"googlenet_v1:inception_4d/3x3_reduce",2.77453,0,0.906982,3059.08,0.912635,3040.13
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic144oc288_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4d/3x3",mb96ic144ih14oc288oh14kh3ph1n"googlenet_v1:inception_4d/3x3",12.7402,0,4.85889,2622.04,4.87131,2615.36
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc32_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4d/5x5_reduce",mb96ic512ih14oc32oh14kh1n"googlenet_v1:inception_4d/5x5_reduce",0.616563,0,0.269043,2291.69,0.282028,2186.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc64_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4d/5x5",mb96ic32ih14oc64oh14kh5ph2n"googlenet_v1:inception_4d/5x5",1.61061,0,0.876953,1836.6,0.882156,1825.77
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v1:loss2/conv",mb96ic528ih4oc128oh4kh1n"googlenet_v1:loss2/conv",0.207618,0,0.812988,255.376,0.815771,254.505
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc256_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/1x1",mb96ic528ih14oc256oh14kh1n"googlenet_v1:inception_4e/1x1",5.08664,0,1.73804,2926.66,1.743,2918.33
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/3x3_reduce",mb96ic528ih14oc160oh14kh1n"googlenet_v1:inception_4e/3x3_reduce",3.17915,0,1.10791,2869.5,1.11189,2859.23
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc320_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4e/3x3",mb96ic160ih14oc320oh14kh3ph1n"googlenet_v1:inception_4e/3x3",15.7286,0,5.55811,2829.86,5.56577,2825.96
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc32_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/5x5_reduce",mb96ic528ih14oc32oh14kh1n"googlenet_v1:inception_4e/5x5_reduce",0.63583,0,0.275879,2304.74,0.282852,2247.93
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc128_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4e/5x5",mb96ic32ih14oc128oh14kh5ph2n"googlenet_v1:inception_4e/5x5",3.22123,0,1.78003,1809.65,1.79114,1798.42
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/pool_proj",mb96ic528ih14oc128oh14kh1n"googlenet_v1:inception_4e/pool_proj",2.54332,0,0.876953,2900.18,0.883943,2877.24
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc256_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/1x1",mb96ic832ih7oc256oh7kh1n"googlenet_v1:inception_5a/1x1",2.00383,0,2.47217,810.555,2.4751,809.594
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc160_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/3x3_reduce",mb96ic832ih7oc160oh7kh1n"googlenet_v1:inception_5a/3x3_reduce",1.25239,0,1.56592,799.782,1.56892,798.254
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc320_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v1:inception_5a/3x3",mb96ic160ih7oc320oh7kh3ph1n"googlenet_v1:inception_5a/3x3",3.54877,0,5.41797,655.001,5.42477,654.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc32_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/5x5_reduce",mb96ic832ih7oc32oh7kh1n"googlenet_v1:inception_5a/5x5_reduce",0.250479,0,0.354004,707.559,0.359911,695.946
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc128_ih7oh7kh5sh1dh0ph2_iw7ow7kw5sw1dw0pw2
perf,"googlenet_v1:inception_5a/5x5",mb96ic32ih7oc128oh7kh5ph2n"googlenet_v1:inception_5a/5x5",0.661389,0,1.77197,373.25,1.78729,370.052
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc128_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/pool_proj",mb96ic832ih7oc128oh7kh1n"googlenet_v1:inception_5a/pool_proj",1.00191,0,1.26294,793.319,1.26585,791.495
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc384_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/1x1",mb96ic832ih7oc384oh7kh1n"googlenet_v1:inception_5b/1x1",3.00574,0,3.68091,816.576,3.68396,815.9
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc192_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/3x3_reduce",mb96ic832ih7oc192oh7kh1n"googlenet_v1:inception_5b/3x3_reduce",1.50287,0,1.86792,804.57,1.8705,803.46
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc384_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v1:inception_5b/3x3",mb96ic192ih7oc384oh7kh3ph1n"googlenet_v1:inception_5b/3x3",5.11024,0,7.33789,696.417,7.34108,696.115
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc48_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/5x5_reduce",mb96ic832ih7oc48oh7kh1n"googlenet_v1:inception_5b/5x5_reduce",0.375718,0,0.498779,753.275,0.504739,744.38
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic48oc128_ih7oh7kh5sh1dh0ph2_iw7ow7kw5sw1dw0pw2
perf,"googlenet_v1:inception_5b/5x5",mb96ic48ih7oc128oh7kh5ph2n"googlenet_v1:inception_5b/5x5",0.992084,0,3.66211,270.905,3.66579,270.633
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"googlenet_v2:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v2:conv1/7x7_s2",22.3132,0,42.3049,527.437,42.3265,527.168
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"googlenet_v2:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v2:conv2/3x3_reduce",2.46625,0,0.785889,3138.17,0.799458,3084.9
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc192_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"googlenet_v2:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v2:conv2/3x3",65.0128,0,17.6099,3691.84,17.637,3686.16
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v2:inception_3a/1x1",1.84969,0,0.664062,2785.41,0.674522,2742.22
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/3x3",mb96ic64ih28oc64oh28kh3ph1n"googlenet_v2:inception_3a/3x3",5.28797,0,1.82983,2889.86,1.83842,2876.37
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc96_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/double3x3a",mb96ic64ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3a",7.93195,0,2.71387,2922.75,2.72426,2911.6
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc96_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/double3x3b",mb96ic96ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3b",11.8979,0,4.01489,2963.45,4.01834,2960.9
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v2:inception_3a/pool_proj",0.924844,0,0.368896,2507.06,0.375901,2460.34
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3b/1x1",mb96ic256ih28oc64oh28kh1n"googlenet_v2:inception_3b/1x1",2.46625,0,0.880127,2802.15,0.900714,2738.11
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic320oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3c/3x3_reduce",mb96ic320ih28oc128oh28kh1n"googlenet_v2:inception_3c/3x3_reduce",6.16563,0,2.02881,3039.04,2.0383,3024.89
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc160_ih28oh14kh3sh2dh0ph1_iw28ow14kw3sw2dw0pw1
perf,"googlenet_v2:inception_3c/3x3",mb96ic128ih28oc160oh14kh3sh2ph1n"googlenet_v2:inception_3c/3x3",6.60996,0,7.57495,872.608,7.5863,871.303
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic320oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3c/double3x3_reduce",mb96ic320ih28oc64oh28kh1n"googlenet_v2:inception_3c/double3x3_reduce",3.08281,0,1.06982,2881.61,1.0806,2852.87
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc96_ih28oh14kh3sh2dh0ph1_iw28ow14kw3sw2dw0pw1
perf,"googlenet_v2:inception_3c/double3x3b",mb96ic96ih28oc96oh14kh3sh2ph1n"googlenet_v2:inception_3c/double3x3b",2.97448,0,3.47314,856.423,3.48569,853.341
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v2:loss1/conv",mb96ic576ih4oc128oh4kh1n"googlenet_v2:loss1/conv",0.226492,0,0.871826,259.791,0.874071,259.124
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc224_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/1x1",mb96ic576ih14oc224oh14kh1n"googlenet_v2:inception_4a/1x1",4.85543,0,1.55298,3126.53,1.55813,3116.2
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/3x3_reduce",mb96ic576ih14oc64oh14kh1n"googlenet_v2:inception_4a/3x3_reduce",1.38727,0,0.493896,2808.82,0.500244,2773.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc96_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/3x3",mb96ic64ih14oc96oh14kh3ph1n"googlenet_v2:inception_4a/3x3",1.88744,0,0.681885,2767.97,0.683814,2760.16
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc96_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/double3x3_reduce",mb96ic576ih14oc96oh14kh1n"googlenet_v2:inception_4a/double3x3_reduce",2.0809,0,0.703857,2956.42,0.709711,2932.04
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc128_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/double3x3a",mb96ic96ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3a",3.77487,0,1.3291,2840.17,1.33188,2834.25
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc128_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/double3x3b",mb96ic128ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3b",5.03316,0,1.74683,2881.32,1.74905,2877.66
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/pool_proj",mb96ic576ih14oc128oh14kh1n"googlenet_v2:inception_4a/pool_proj",2.77453,0,0.909912,3049.23,0.913569,3037.03
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc192_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4b/1x1",mb96ic576ih14oc192oh14kh1n"googlenet_v2:inception_4b/1x1",4.1618,0,1.33789,3110.72,1.34167,3101.96
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4c/1x1",mb96ic576ih14oc160oh14kh1n"googlenet_v2:inception_4c/1x1",3.46817,0,1.12598,3080.14,1.13014,3068.8
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc160_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4c/3x3",mb96ic128ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/3x3",6.29146,0,2.177,2889.96,2.18006,2885.91
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc160_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4c/double3x3b",mb96ic160ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/double3x3b",7.86432,0,2.81299,2795.72,2.81776,2790.98
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/3x3",mb96ic128ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/3x3",7.54975,0,2.59985,2903.91,2.60372,2899.6
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/double3x3a",mb96ic160ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3a",9.43718,0,3.36377,2805.54,3.36808,2801.94
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/double3x3b",mb96ic192ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3b",11.3246,0,3.85791,2935.43,3.8636,2931.11
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih14oh7kh3sh2dh0ph1_iw14ow7kw3sw2dw0pw1
perf,"googlenet_v2:inception_4e/3x3",mb96ic128ih14oc192oh7kh3sh2ph1n"googlenet_v2:inception_4e/3x3",1.88744,0,8.03296,234.962,8.04225,234.69
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4e/double3x3a",mb96ic192ih14oc256oh14kh3ph1n"googlenet_v2:inception_4e/double3x3a",15.0995,0,5.11694,2950.88,5.12188,2948.04
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc256_ih14oh7kh3sh2dh0ph1_iw14ow7kw3sw2dw0pw1
perf,"googlenet_v2:inception_4e/double3x3b",mb96ic256ih14oc256oh7kh3sh2ph1n"googlenet_v2:inception_4e/double3x3b",5.03316,0,21.499,234.111,21.5102,233.99
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc128_ih2oh2kh1sh1dh0ph0_iw2ow2kw1sw1dw0pw0
perf,"googlenet_v2:loss2/conv",mb96ic1024ih2oc128oh2kh1n"googlenet_v2:loss2/conv",0.100663,0,1.81494,55.4637,1.81767,55.3804
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc352_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/1x1",mb96ic1024ih7oc352oh7kh1n"googlenet_v2:inception_5a/1x1",3.39109,0,4.93799,686.736,4.94084,686.34
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc192_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/3x3_reduce",mb96ic1024ih7oc192oh7kh1n"googlenet_v2:inception_5a/3x3_reduce",1.84969,0,2.71777,680.589,2.72091,679.804
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc320_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/3x3",mb96ic192ih7oc320oh7kh3ph1n"googlenet_v2:inception_5a/3x3",4.25853,0,6.11987,695.853,6.12335,695.457
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc160_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/double3x3_reduce",mb96ic1024ih7oc160oh7kh1n"googlenet_v2:inception_5a/double3x3_reduce",1.54141,0,2.27393,677.861,2.27712,676.91
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/double3x3a",mb96ic160ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3a",2.48414,0,3.80518,652.832,3.80989,652.025
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic224oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/double3x3b",mb96ic224ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3b",3.4778,0,5.28906,657.545,5.29561,656.733
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc128_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/pool_proj",mb96ic1024ih7oc128oh7kh1n"googlenet_v2:inception_5a/pool_proj",1.23313,0,1.82983,673.9,1.83338,672.597
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5b/double3x3a",mb96ic192ih7oc224oh7kh3ph1n"googlenet_v2:inception_5b/double3x3a",2.98097,0,4.29785,693.595,4.30065,693.144
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic3oc32_ih299oh149kh3sh2dh0ph0_iw299ow149kw3sw2dw0pw0
perf,"googlenet_v3:conv_conv2d",mb22ic3ih299oc32oh149kh3sh2n"googlenet_v3:conv_conv2d",0.843993,0,1.74316,484.173,1.76794,477.389
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic32oc32_ih149oh147kh3sh1dh0ph0_iw149ow147kw3sw1dw0pw0
perf,"googlenet_v3:conv_1_1_conv2d",mb22ic32ih149oc32oh147kh3n"googlenet_v3:conv_1_1_conv2d",8.76254,0,37.4629,233.899,37.4835,233.771
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic32oc64_ih147oh147kh3sh1dh0ph1_iw147ow147kw3sw1dw0pw1
perf,"googlenet_v3:conv_2_2_conv2d",mb22ic32ih147oc64oh147kh3ph1n"googlenet_v3:conv_2_2_conv2d",17.3665,0,5.05078,3438.37,5.05992,3432.17
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic64oc80_ih73oh73kh1sh1dh0ph0_iw73ow73kw1sw1dw0pw0
perf,"googlenet_v3:conv_3_3_conv2d",mb22ic64ih73oc80oh73kh1n"googlenet_v3:conv_3_3_conv2d",1.20052,0,0.513916,2336.02,0.527237,2277
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic80oc192_ih73oh71kh3sh1dh0ph0_iw73ow71kw3sw1dw0pw0
perf,"googlenet_v3:conv_4_4_conv2d",mb22ic80ih73oc192oh71kh3n"googlenet_v3:conv_4_4_conv2d",30.6622,0,131.956,232.367,132.063,232.178
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_conv_conv2d",mb22ic192ih35oc64oh35kh1n"googlenet_v3:mixed_conv_conv2d",0.662323,0,0.25,2649.29,0.254309,2604.4
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_tower_conv_conv2d",mb22ic192ih35oc48oh35kh1n"googlenet_v3:mixed_tower_conv_conv2d",0.496742,0,0.202881,2448.44,0.207253,2396.79
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic48oc64_ih35oh35kh5sh1dh0ph2_iw35ow35kw5sw1dw0pw2
perf,"googlenet_v3:mixed_tower_conv_1_conv2d",mb22ic48ih35oc64oh35kh5ph2n"googlenet_v3:mixed_tower_conv_1_conv2d",3.86053,0,2.229,1731.95,2.23103,1730.38
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic64oc96_ih35oh35kh3sh1dh0ph1_iw35ow35kw3sw1dw0pw1
perf,"googlenet_v3:mixed_tower_1_conv_1_conv2d",mb22ic64ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_1_conv2d",2.86799,0,0.880859,3255.91,0.883298,3246.92
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic96oc96_ih35oh35kh3sh1dh0ph1_iw35ow35kw3sw1dw0pw1
perf,"googlenet_v3:mixed_tower_1_conv_2_conv2d",mb22ic96ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_2_conv2d",4.30199,0,1.29907,3311.59,1.30254,3302.77
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc32_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_tower_2_conv_conv2d",mb22ic192ih35oc32oh35kh1n"googlenet_v3:mixed_tower_2_conv_conv2d",0.331162,0,0.156006,2122.75,0.159641,2074.41
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic256oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_1_conv_conv2d",mb22ic256ih35oc64oh35kh1n"googlenet_v3:mixed_1_conv_conv2d",0.883098,0,0.315918,2795.34,0.321348,2748.11
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic256oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_1_tower_conv_conv2d",mb22ic256ih35oc48oh35kh1n"googlenet_v3:mixed_1_tower_conv_conv2d",0.662323,0,0.255859,2588.62,0.260611,2541.42
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_2_conv_conv2d",mb22ic288ih35oc64oh35kh1n"googlenet_v3:mixed_2_conv_conv2d",0.993485,0,0.388916,2554.5,0.400155,2482.75
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_2_tower_conv_conv2d",mb22ic288ih35oc48oh35kh1n"googlenet_v3:mixed_2_tower_conv_conv2d",0.745114,0,0.305908,2435.74,0.317045,2350.18
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc384_ih35oh17kh3sh2dh0ph0_iw35ow17kw3sw2dw0pw0
perf,"googlenet_v3:mixed_3_conv_conv2d",mb22ic288ih35oc384oh17kh3sh2n"googlenet_v3:mixed_3_conv_conv2d",12.6566,0,31.2581,404.907,32.2182,392.84
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic96oc96_ih35oh17kh3sh2dh0ph0_iw35ow17kw3sw2dw0pw0
perf,"googlenet_v3:mixed_3_tower_conv_2_conv2d",mb22ic96ih35oc96oh17kh3sh2n"googlenet_v3:mixed_3_tower_conv_2_conv2d",1.05472,0,1.93604,544.781,1.94811,541.405
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_conv_conv2d",mb22ic768ih17oc192oh17kh1n"googlenet_v3:mixed_4_conv_conv2d",1.87505,0,0.917969,2042.61,0.92164,2034.47
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc128_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_conv_conv2d",mb22ic768ih17oc128oh17kh1n"googlenet_v3:mixed_4_tower_conv_conv2d",1.25003,0,0.631836,1978.41,0.63566,1966.51
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc128_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_4_tower_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_conv_1_conv2d",1.31131,0,0.914795,1433.45,0.91651,1430.76
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_conv_2_conv2d",mb22ic128ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_conv_2_conv2d",1.96696,0,1.36694,1438.95,1.36915,1436.63
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc128_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",1.31131,0,0.925781,1416.44,0.927531,1413.76
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",mb22ic128ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",1.96696,0,1.35083,1456.12,1.35239,1454.44
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc160_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_conv_conv2d",mb22ic768ih17oc160oh17kh1n"googlenet_v3:mixed_5_tower_conv_conv2d",1.56254,0,0.774902,2016.44,0.778673,2006.67
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc160_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_5_tower_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_conv_1_conv2d",2.04892,0,1.51489,1352.52,1.51747,1350.23
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_conv_2_conv2d",mb22ic160ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_conv_2_conv2d",2.45871,0,1.82715,1345.65,1.82958,1343.86
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc160_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",2.04892,0,1.52979,1339.35,1.53198,1337.43
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",mb22ic160ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",2.45871,0,1.81006,1358.36,1.81211,1356.82
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_7_tower_conv_1_conv2d",mb22ic192ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_7_tower_conv_1_conv2d",2.95045,0,2.61499,1128.28,2.6171,1127.37
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_7_tower_conv_2_conv2d",mb22ic192ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_7_tower_conv_2_conv2d",2.95045,0,2.63306,1120.54,2.63533,1119.57
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc320_ih17oh8kh3sh2dh0ph0_iw17ow8kw3sw2dw0pw0
perf,"googlenet_v3:mixed_8_tower_conv_1_conv2d",mb22ic192ih17oc320oh8kh3sh2n"googlenet_v3:mixed_8_tower_conv_1_conv2d",1.55714,0,5.1189,304.194,5.12886,303.603
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh8kh3sh2dh0ph0_iw17ow8kw3sw2dw0pw0
perf,"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",mb22ic192ih17oc192oh8kh3sh2n"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",0.934281,0,3.08618,302.73,3.09452,301.915
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc320_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_conv_conv2d",mb22ic1280ih8oc320oh8kh1n"googlenet_v3:mixed_9_conv_conv2d",1.15343,0,1.25879,916.304,1.26316,913.134
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_conv_conv2d",mb22ic1280ih8oc384oh8kh1n"googlenet_v3:mixed_9_tower_conv_conv2d",1.38412,0,1.50293,920.948,1.50726,918.302
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic384oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw3sw1dw0pw1
perf,"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",mb22ic384ih8iw8oc384oh8ow8kh1kw3ph0pw1n"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",1.1419,0,1.78394,640.101,1.78534,639.599
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic384oc384_ih8oh8kh3sh1dh0ph1_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",mb22ic384ih8iw8oc384oh8ow8kh3kw1ph1pw0n"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",1.1419,0,1.78979,638.006,1.79175,637.308
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc448_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_1_conv_conv2d",mb22ic1280ih8oc448oh8kh1n"googlenet_v3:mixed_9_tower_1_conv_conv2d",1.61481,0,1.74585,924.941,1.75111,922.163
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic448oc384_ih8oh8kh3sh1dh0ph1_iw8ow8kw3sw1dw0pw1
perf,"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",mb22ic448ih8oc384oh8kh3ph1n"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",3.66359,0,4.43188,826.645,4.43947,825.233
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc192_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_2_conv_conv2d",mb22ic1280ih8oc192oh8kh1n"googlenet_v3:mixed_9_tower_2_conv_conv2d",0.69206,0,0.771973,896.483,0.775532,892.368
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc320_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_conv_conv2d",mb22ic2048ih8oc320oh8kh1n"googlenet_v3:mixed_10_conv_conv2d",1.84549,0,7.5459,244.569,7.5538,244.313
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_conv_conv2d",mb22ic2048ih8oc384oh8kh1n"googlenet_v3:mixed_10_tower_conv_conv2d",2.21459,0,9.0481,244.758,9.05787,244.494
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc448_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_1_conv_conv2d",mb22ic2048ih8oc448oh8kh1n"googlenet_v3:mixed_10_tower_1_conv_conv2d",2.58369,0,10.552,244.853,10.5612,244.641
 prim convolution,ve-fwd:nchw,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc192_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_2_conv_conv2d",mb22ic2048ih8oc192oh8kh1n"googlenet_v3:mixed_10_tower_2_conv_conv2d",1.1073,0,4.54395,243.686,4.55075,243.322
tests:169 passed:0 skipped:0 mistrusted:0 unimplemented:0 failed:0
total perf: min(ms):1394.9 avg(ms):1397.91


$ OMP_NUM_THREADS=8 build/tests/benchdnn/benchdnn --conv --mode=PERF --cfg=f32 --dir=FWD_B --batch=build/tests/benchdnn/inputs/conv_all
benchdnn --conv --mode=PERF -v0 ... init omp_max_thr=8  conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:ncdhw fwei:goidhw fbia:x fdst:ncdhw,alg:convolution_direct,mb1_g1ic256oc512_id10od8kd3sd1dd0pd0_ih11oh9kh3sh1dh0ph0_iw11ow9kw3sw1dw0pw0
perf,"3d_unet:conv_8",mb1ic256id10ih11iw11oc512od8oh9ow9kd3kh3kw3n"3d_unet:conv_8",4.58647,0,8.625,531.765,8.63721,531.013
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g1ic3oc96_ih227oh55kh11sh4dh0ph0_iw227ow55kw11sw4dw0pw0
perf,"alexnet:conv1",mb256ic3ih227oc96oh55kh11sh4n"alexnet:conv1",53.9726,0,193.678,278.672,193.698,278.644
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic96oc256_ih27oh27kh5sh1dh0ph2_iw27ow27kw5sw1dw0pw2
perf,"alexnet:conv2",g2mb256ic96ih27oc256oh27kh5ph2n"alexnet:conv2",104.696,0,38.189,2741.53,38.2197,2739.33
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g1ic256oc384_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv3",mb256ic256ih13oc384oh13kh3ph1n"alexnet:conv3",68.904,0,61.6741,1117.23,61.679,1117.14
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic384oc384_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv4",g2mb256ic384ih13oc384oh13kh3ph1n"alexnet:conv4",51.678,0,25.7219,2009.1,25.7319,2008.32
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb256_g2ic384oc256_ih13oh13kh3sh1dh0ph1_iw13ow13kw3sw1dw0pw1
perf,"alexnet:conv5",g2mb256ic384ih13oc256oh13kh3ph1n"alexnet:conv5",34.452,0,17.7932,1936.24,17.7991,1935.61
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic3oc64_ih224oh224kh3sh1dh0ph1_iw224ow224kw3sw1dw0pw1
perf,"vgg_19:conv1_1",mb64ic3ih224oc64oh224kh3ph1n"vgg_19:conv1_1",11.0322,0,444.782,24.8035,444.837,24.8005
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic64oc64_ih224oh224kh3sh1dh0ph1_iw224ow224kw3sw1dw0pw1
perf,"vgg_19:conv1_2",mb64ic64ih224oc64oh224kh3ph1n"vgg_19:conv1_2",235.353,0,2598.4,90.5761,2601.89,90.4547
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic64oc128_ih112oh112kh3sh1dh0ph1_iw112ow112kw3sw1dw0pw1
perf,"vgg_19:conv2_1",mb64ic64ih112oc128oh112kh3ph1n"vgg_19:conv2_1",116.975,0,609.166,192.025,609.752,191.84
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic128oc128_ih112oh112kh3sh1dh0ph1_iw112ow112kw3sw1dw0pw1
perf,"vgg_19:conv2_2",mb64ic128ih112oc128oh112kh3ph1n"vgg_19:conv2_2",233.95,0,1217.91,192.091,1218.49,192
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic128oc256_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"vgg_19:conv3_1",mb64ic128ih56oc256oh56kh3ph1n"vgg_19:conv3_1",115.578,0,33.167,3484.74,33.1985,3481.43
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic256oc256_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"vgg_19:conv3_2",mb64ic256ih56oc256oh56kh3ph1n"vgg_19:conv3_2",231.156,0,69.064,3346.99,69.0915,3345.66
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic256oc512_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"vgg_19:conv4_1",mb64ic256ih28oc512oh28kh3ph1n"vgg_19:conv4_1",112.81,0,51.1899,2203.75,51.1994,2203.35
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic512oc512_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"vgg_19:conv4_2",mb64ic512ih28oc512oh28kh3ph1n"vgg_19:conv4_2",225.62,0,128.069,1761.71,128.083,1761.52
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb64_g1ic512oc512_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"vgg_19:conv5_1",mb64ic512ih14oc512oh14kh3ph1n"vgg_19:conv5_1",53.6871,0,68.876,779.475,68.8827,779.399
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"resnet_50:conv1",mb50ic3ih224oc64oh112kh7sh2ph3n"resnet_50:conv1",11.6215,0,475.668,24.4318,475.827,24.4237
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc256_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2a_branch1",mb50ic64ih56oc256oh56kh1n"resnet_50:res2a_branch1",5.13802,0,1.82397,2816.94,1.8327,2803.52
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2a_branch2a",mb50ic64ih56oc64oh56kh1n"resnet_50:res2a_branch2a",1.28451,0,0.510986,2513.78,0.521899,2461.21
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic64oc64_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"resnet_50:res2a_branch2b",mb50ic64ih56oc64oh56kh3ph1n"resnet_50:res2a_branch2b",11.2869,0,4.71997,2391.32,4.73282,2384.82
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"resnet_50:res2b_branch2a",mb50ic256ih56oc64oh56kh1n"resnet_50:res2b_branch2a",5.13802,0,1.6499,3114.14,1.65899,3097.08
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc512_ih56oh28kh1sh2dh0ph0_iw56ow28kw1sw2dw0pw0
perf,"resnet_50:res3a_branch1",mb50ic256ih56oc512oh28kh1sh2n"resnet_50:res3a_branch1",10.276,0,5.40088,1902.66,5.40791,1900.19
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc128_ih56oh28kh1sh2dh0ph0_iw56ow28kw1sw2dw0pw0
perf,"resnet_50:res3a_branch2a",mb50ic256ih56oc128oh28kh1sh2n"resnet_50:res3a_branch2a",2.56901,0,1.58887,1616.88,1.59393,1611.74
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic128oc128_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"resnet_50:res3a_branch2b",mb50ic128ih28oc128oh28kh3ph1n"resnet_50:res3a_branch2b",11.0166,0,5.49805,2003.73,5.50511,2001.16
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic128oc512_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"resnet_50:res3a_branch2c",mb50ic128ih28oc512oh28kh1n"resnet_50:res3a_branch2c",5.13802,0,2.63892,1947.02,2.64712,1940.99
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"resnet_50:res3b_branch2a",mb50ic512ih28oc128oh28kh1n"resnet_50:res3b_branch2a",5.13802,0,3.10498,1654.77,3.11192,1651.08
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc1024_ih28oh14kh1sh2dh0ph0_iw28ow14kw1sw2dw0pw0
perf,"resnet_50:res4a_branch1",mb50ic512ih28oc1024oh14kh1sh2n"resnet_50:res4a_branch1",10.276,0,13.7759,745.945,13.7801,745.716
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc256_ih28oh14kh1sh2dh0ph0_iw28ow14kw1sw2dw0pw0
perf,"resnet_50:res4a_branch2a",mb50ic512ih28oc256oh14kh1sh2n"resnet_50:res4a_branch2a",2.56901,0,3.50903,732.114,3.51234,731.425
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"resnet_50:res4a_branch2b",mb50ic256ih14oc256oh14kh3ph1n"resnet_50:res4a_branch2b",10.4858,0,9.54297,1098.79,9.54952,1098.04
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic256oc1024_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"resnet_50:res4a_branch2c",mb50ic256ih14oc1024oh14kh1n"resnet_50:res4a_branch2c",5.13802,0,4.34204,1183.32,4.34902,1181.42
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc256_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"resnet_50:res4b_branch2a",mb50ic1024ih14oc256oh14kh1n"resnet_50:res4b_branch2a",5.13802,0,6.64697,772.987,6.6518,772.426
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc2048_ih14oh7kh1sh2dh0ph0_iw14ow7kw1sw2dw0pw0
perf,"resnet_50:res5a_branch1",mb50ic1024ih14oc2048oh7kh1sh2n"resnet_50:res5a_branch1",10.276,0,32.1621,319.508,32.2355,318.78
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic1024oc512_ih14oh7kh1sh2dh0ph0_iw14ow7kw1sw2dw0pw0
perf,"resnet_50:res5a_branch2a",mb50ic1024ih14oc512oh7kh1sh2n"resnet_50:res5a_branch2a",2.56901,0,8.43091,304.713,8.49399,302.45
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc512_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"resnet_50:res5a_branch2b",mb50ic512ih7oc512oh7kh3ph1n"resnet_50:res5a_branch2b",9.4634,0,37.5549,251.988,37.5606,251.95
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic512oc2048_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"resnet_50:res5a_branch2c",mb50ic512ih7oc2048oh7kh1n"resnet_50:res5a_branch2c",5.13802,0,16.116,318.816,16.1199,318.738
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb50_g1ic2048oc512_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"resnet_50:res5b_branch2a",mb50ic2048ih7oc512oh7kh1n"resnet_50:res5b_branch2a",5.13802,0,14.6821,349.951,15.3106,335.586
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"googlenet_v1:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v1:conv1/7x7_s2",22.3132,0,910.205,24.5145,910.282,24.5124
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"googlenet_v1:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v1:conv2/3x3_reduce",2.46625,0,0.837891,2943.4,0.856005,2881.12
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc192_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"googlenet_v1:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v1:conv2/3x3",65.0128,0,19.1189,3400.45,19.135,3397.58
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v1:inception_3a/1x1",1.84969,0,0.753906,2453.47,0.760289,2432.87
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc96_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/3x3_reduce",mb96ic192ih28oc96oh28kh1n"googlenet_v1:inception_3a/3x3_reduce",2.77453,0,1.0918,2541.25,1.09984,2522.66
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc128_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v1:inception_3a/3x3",mb96ic96ih28oc128oh28kh3ph1n"googlenet_v1:inception_3a/3x3",15.8639,0,6.94019,2285.8,6.95245,2281.77
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc16_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/5x5_reduce",mb96ic192ih28oc16oh28kh1n"googlenet_v1:inception_3a/5x5_reduce",0.462422,0,0.312988,1477.44,0.317952,1454.37
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic16oc32_ih28oh28kh5sh1dh0ph2_iw28ow28kw5sw1dw0pw2
perf,"googlenet_v1:inception_3a/5x5",mb96ic16ih28oc32oh28kh5ph2n"googlenet_v1:inception_3a/5x5",1.76515,0,2.354,749.849,2.35741,748.765
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v1:inception_3a/pool_proj",0.924844,0,0.411865,2245.5,0.416439,2220.84
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/1x1",mb96ic256ih28oc128oh28kh1n"googlenet_v1:inception_3b/1x1",4.9325,0,2.20508,2236.88,2.21664,2225.22
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v1:inception_3b/3x3",mb96ic128ih28oc192oh28kh3ph1n"googlenet_v1:inception_3b/3x3",31.7278,0,13.407,2366.51,13.4141,2365.26
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/5x5_reduce",mb96ic256ih28oc32oh28kh1n"googlenet_v1:inception_3b/5x5_reduce",1.23313,0,0.583008,2115.11,0.589232,2092.77
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc96_ih28oh28kh5sh1dh0ph2_iw28ow28kw5sw1dw0pw2
perf,"googlenet_v1:inception_3b/5x5",mb96ic32ih28oc96oh28kh5ph2n"googlenet_v1:inception_3b/5x5",10.5909,0,5.68018,1864.53,5.6889,1861.67
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v1:inception_3b/pool_proj",mb96ic256ih28oc64oh28kh1n"googlenet_v1:inception_3b/pool_proj",2.46625,0,1.12598,2190.32,1.13623,2170.55
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc192_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/1x1",mb96ic480ih14oc192oh14kh1n"googlenet_v1:inception_4a/1x1",3.46817,0,1.34912,2570.68,1.35853,2552.89
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc96_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/3x3_reduce",mb96ic480ih14oc96oh14kh1n"googlenet_v1:inception_4a/3x3_reduce",1.73408,0,0.712891,2432.47,0.720597,2406.45
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc208_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4a/3x3",mb96ic96ih14oc208oh14kh3ph1n"googlenet_v1:inception_4a/3x3",6.13417,0,2.94409,2083.55,2.95146,2078.35
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc16_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/5x5_reduce",mb96ic480ih14oc16oh14kh1n"googlenet_v1:inception_4a/5x5_reduce",0.289014,0,0.262939,1099.16,0.267069,1082.17
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic16oc48_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4a/5x5",mb96ic16ih14oc48oh14kh5ph2n"googlenet_v1:inception_4a/5x5",0.60398,0,0.789062,765.44,0.792363,762.251
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic480oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4a/pool_proj",mb96ic480ih14oc64oh14kh1n"googlenet_v1:inception_4a/pool_proj",1.15606,0,0.501953,2303.11,0.509449,2269.23
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v1:loss1/conv",mb96ic512ih4oc128oh4kh1n"googlenet_v1:loss1/conv",0.201327,0,2.71582,74.131,2.71804,74.0706
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/1x1",mb96ic512ih14oc160oh14kh1n"googlenet_v1:inception_4b/1x1",3.08281,0,3.55103,868.147,3.5557,867.006
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc112_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/3x3_reduce",mb96ic512ih14oc112oh14kh1n"googlenet_v1:inception_4b/3x3_reduce",2.15797,0,2.50781,860.499,2.51128,859.31
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic112oc224_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4b/3x3",mb96ic112ih14oc224oh14kh3ph1n"googlenet_v1:inception_4b/3x3",7.70703,0,3.43481,2243.8,3.44259,2238.73
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc24_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/5x5_reduce",mb96ic512ih14oc24oh14kh1n"googlenet_v1:inception_4b/5x5_reduce",0.462422,0,0.537109,860.946,0.54038,855.734
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic24oc64_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4b/5x5",mb96ic24ih14oc64oh14kh5ph2n"googlenet_v1:inception_4b/5x5",1.20796,0,1.0271,1176.09,1.03271,1169.7
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4b/pool_proj",mb96ic512ih14oc64oh14kh1n"googlenet_v1:inception_4b/pool_proj",1.23313,0,1.35791,908.105,1.36243,905.095
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4c/1x1",mb96ic512ih14oc128oh14kh1n"googlenet_v1:inception_4c/1x1",2.46625,0,2.81885,874.915,2.82275,873.706
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4c/3x3",mb96ic128ih14oc256oh14kh3ph1n"googlenet_v1:inception_4c/3x3",10.0663,0,5.81689,1730.53,5.8199,1729.64
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc144_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4d/3x3_reduce",mb96ic512ih14oc144oh14kh1n"googlenet_v1:inception_4d/3x3_reduce",2.77453,0,3.23804,856.856,3.24194,855.825
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic144oc288_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4d/3x3",mb96ic144ih14oc288oh14kh3ph1n"googlenet_v1:inception_4d/3x3",12.7402,0,5.56592,2288.97,5.57514,2285.18
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic512oc32_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4d/5x5_reduce",mb96ic512ih14oc32oh14kh1n"googlenet_v1:inception_4d/5x5_reduce",0.616563,0,0.626953,983.427,0.63069,977.601
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc64_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4d/5x5",mb96ic32ih14oc64oh14kh5ph2n"googlenet_v1:inception_4d/5x5",1.61061,0,1.14697,1404.23,1.15173,1398.43
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v1:loss2/conv",mb96ic528ih4oc128oh4kh1n"googlenet_v1:loss2/conv",0.207618,0,0.914062,227.138,0.919454,225.806
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc256_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/1x1",mb96ic528ih14oc256oh14kh1n"googlenet_v1:inception_4e/1x1",5.08664,0,1.93506,2628.68,1.94385,2616.78
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/3x3_reduce",mb96ic528ih14oc160oh14kh1n"googlenet_v1:inception_4e/3x3_reduce",3.17915,0,1.23877,2566.38,1.24513,2553.27
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc320_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v1:inception_4e/3x3",mb96ic160ih14oc320oh14kh3ph1n"googlenet_v1:inception_4e/3x3",15.7286,0,6.7439,2332.28,6.75838,2327.28
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc32_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/5x5_reduce",mb96ic528ih14oc32oh14kh1n"googlenet_v1:inception_4e/5x5_reduce",0.63583,0,0.307861,2065.31,0.311802,2039.21
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc128_ih14oh14kh5sh1dh0ph2_iw14ow14kw5sw1dw0pw2
perf,"googlenet_v1:inception_4e/5x5",mb96ic32ih14oc128oh14kh5ph2n"googlenet_v1:inception_4e/5x5",3.22123,0,1.84521,1745.72,1.85053,1740.7
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic528oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v1:inception_4e/pool_proj",mb96ic528ih14oc128oh14kh1n"googlenet_v1:inception_4e/pool_proj",2.54332,0,1.00684,2526.05,1.01242,2512.13
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc256_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/1x1",mb96ic832ih7oc256oh7kh1n"googlenet_v1:inception_5a/1x1",2.00383,0,1.86694,1073.32,1.87021,1071.44
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc160_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/3x3_reduce",mb96ic832ih7oc160oh7kh1n"googlenet_v1:inception_5a/3x3_reduce",1.25239,0,1.48706,842.194,1.49119,839.861
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc320_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v1:inception_5a/3x3",mb96ic160ih7oc320oh7kh3ph1n"googlenet_v1:inception_5a/3x3",3.54877,0,3.36401,1054.92,3.36838,1053.55
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc32_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/5x5_reduce",mb96ic832ih7oc32oh7kh1n"googlenet_v1:inception_5a/5x5_reduce",0.250479,0,0.398926,627.883,0.403045,621.465
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic32oc128_ih7oh7kh5sh1dh0ph2_iw7ow7kw5sw1dw0pw2
perf,"googlenet_v1:inception_5a/5x5",mb96ic32ih7oc128oh7kh5ph2n"googlenet_v1:inception_5a/5x5",0.661389,0,1.27197,519.971,1.27479,518.821
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc128_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5a/pool_proj",mb96ic832ih7oc128oh7kh1n"googlenet_v1:inception_5a/pool_proj",1.00191,0,1.35596,738.898,1.35939,737.03
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc384_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/1x1",mb96ic832ih7oc384oh7kh1n"googlenet_v1:inception_5b/1x1",3.00574,0,2.48584,1209.15,2.48933,1207.45
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc192_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/3x3_reduce",mb96ic832ih7oc192oh7kh1n"googlenet_v1:inception_5b/3x3_reduce",1.50287,0,1.61377,931.28,1.61682,929.52
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc384_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v1:inception_5b/3x3",mb96ic192ih7oc384oh7kh3ph1n"googlenet_v1:inception_5b/3x3",5.11024,0,5.146,993.051,5.1489,992.491
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic832oc48_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v1:inception_5b/5x5_reduce",mb96ic832ih7oc48oh7kh1n"googlenet_v1:inception_5b/5x5_reduce",0.375718,0,0.714844,525.594,0.720981,521.12
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic48oc128_ih7oh7kh5sh1dh0ph2_iw7ow7kw5sw1dw0pw2
perf,"googlenet_v1:inception_5b/5x5",mb96ic48ih7oc128oh7kh5ph2n"googlenet_v1:inception_5b/5x5",0.992084,0,2.06299,480.897,2.06877,479.552
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic3oc64_ih224oh112kh7sh2dh0ph3_iw224ow112kw7sw2dw0pw3
perf,"googlenet_v2:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v2:conv1/7x7_s2",22.3132,0,910.144,24.5161,910.301,24.5119
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih56oh56kh1sh1dh0ph0_iw56ow56kw1sw1dw0pw0
perf,"googlenet_v2:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v2:conv2/3x3_reduce",2.46625,0,0.841064,2932.3,0.855118,2884.1
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc192_ih56oh56kh3sh1dh0ph1_iw56ow56kw3sw1dw0pw1
perf,"googlenet_v2:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v2:conv2/3x3",65.0128,0,19.1331,3397.93,19.154,3394.22
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v2:inception_3a/1x1",1.84969,0,0.750977,2463.04,0.758319,2439.2
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc64_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/3x3",mb96ic64ih28oc64oh28kh3ph1n"googlenet_v2:inception_3a/3x3",5.28797,0,2.55981,2065.76,2.56576,2060.98
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc96_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/double3x3a",mb96ic64ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3a",7.93195,0,3.52295,2251.51,3.52862,2247.89
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc96_ih28oh28kh3sh1dh0ph1_iw28ow28kw3sw1dw0pw1
perf,"googlenet_v2:inception_3a/double3x3b",mb96ic96ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3b",11.8979,0,5.479,2171.55,5.48894,2167.62
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc32_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v2:inception_3a/pool_proj",0.924844,0,0.411865,2245.5,0.416075,2222.78
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3b/1x1",mb96ic256ih28oc64oh28kh1n"googlenet_v2:inception_3b/1x1",2.46625,0,1.12598,2190.32,1.13637,2170.29
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic320oc128_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3c/3x3_reduce",mb96ic320ih28oc128oh28kh1n"googlenet_v2:inception_3c/3x3_reduce",6.16563,0,2.26709,2719.62,2.27891,2705.52
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc160_ih28oh14kh3sh2dh0ph1_iw28ow14kw3sw2dw0pw1
perf,"googlenet_v2:inception_3c/3x3",mb96ic128ih28oc160oh14kh3sh2ph1n"googlenet_v2:inception_3c/3x3",6.60996,0,3.7771,1750.01,3.78124,1748.09
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic320oc64_ih28oh28kh1sh1dh0ph0_iw28ow28kw1sw1dw0pw0
perf,"googlenet_v2:inception_3c/double3x3_reduce",mb96ic320ih28oc64oh28kh1n"googlenet_v2:inception_3c/double3x3_reduce",3.08281,0,1.18506,2601.4,1.19282,2584.47
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc96_ih28oh14kh3sh2dh0ph1_iw28ow14kw3sw2dw0pw1
perf,"googlenet_v2:inception_3c/double3x3b",mb96ic96ih28oc96oh14kh3sh2ph1n"googlenet_v2:inception_3c/double3x3b",2.97448,0,1.53101,1942.83,1.53555,1937.08
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc128_ih4oh4kh1sh1dh0ph0_iw4ow4kw1sw1dw0pw0
perf,"googlenet_v2:loss1/conv",mb96ic576ih4oc128oh4kh1n"googlenet_v2:loss1/conv",0.226492,0,1.052,215.297,1.05556,214.571
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc224_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/1x1",mb96ic576ih14oc224oh14kh1n"googlenet_v2:inception_4a/1x1",4.85543,0,1.99097,2438.73,1.99633,2432.18
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc64_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/3x3_reduce",mb96ic576ih14oc64oh14kh1n"googlenet_v2:inception_4a/3x3_reduce",1.38727,0,0.604004,2296.78,0.608475,2279.91
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic64oc96_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/3x3",mb96ic64ih14oc96oh14kh3ph1n"googlenet_v2:inception_4a/3x3",1.88744,0,1.02905,1834.15,1.0327,1827.68
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc96_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/double3x3_reduce",mb96ic576ih14oc96oh14kh1n"googlenet_v2:inception_4a/double3x3_reduce",2.0809,0,0.87793,2370.23,0.8826,2357.69
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic96oc128_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/double3x3a",mb96ic96ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3a",3.77487,0,1.87695,2011.17,1.88133,2006.49
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc128_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4a/double3x3b",mb96ic128ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3b",5.03316,0,3.04688,1651.91,3.0506,1649.89
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc128_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4a/pool_proj",mb96ic576ih14oc128oh14kh1n"googlenet_v2:inception_4a/pool_proj",2.77453,0,1.1521,2408.24,1.15839,2395.17
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc192_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4b/1x1",mb96ic576ih14oc192oh14kh1n"googlenet_v2:inception_4b/1x1",4.1618,0,1.70093,2446.78,1.70829,2436.23
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic576oc160_ih14oh14kh1sh1dh0ph0_iw14ow14kw1sw1dw0pw0
perf,"googlenet_v2:inception_4c/1x1",mb96ic576ih14oc160oh14kh1n"googlenet_v2:inception_4c/1x1",3.46817,0,1.42896,2427.06,1.43398,2418.56
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc160_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4c/3x3",mb96ic128ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/3x3",6.29146,0,3.74097,1681.77,3.74368,1680.55
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc160_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4c/double3x3b",mb96ic160ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/double3x3b",7.86432,0,3.63794,2161.75,3.64637,2156.75
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/3x3",mb96ic128ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/3x3",7.54975,0,4.4292,1704.54,4.43246,1703.29
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/double3x3a",mb96ic160ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3a",9.43718,0,4.26099,2214.79,4.2682,2211.05
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc192_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4d/double3x3b",mb96ic192ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3b",11.3246,0,5.31421,2131.01,5.32326,2127.39
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic128oc192_ih14oh7kh3sh2dh0ph1_iw14ow7kw3sw2dw0pw1
perf,"googlenet_v2:inception_4e/3x3",mb96ic128ih14oc192oh7kh3sh2ph1n"googlenet_v2:inception_4e/3x3",1.88744,0,2.91895,646.616,2.92325,645.663
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc256_ih14oh14kh3sh1dh0ph1_iw14ow14kw3sw1dw0pw1
perf,"googlenet_v2:inception_4e/double3x3a",mb96ic192ih14oc256oh14kh3ph1n"googlenet_v2:inception_4e/double3x3a",15.0995,0,6.92993,2178.88,6.93923,2175.96
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic256oc256_ih14oh7kh3sh2dh0ph1_iw14ow7kw3sw2dw0pw1
perf,"googlenet_v2:inception_4e/double3x3b",mb96ic256ih14oc256oh7kh3sh2ph1n"googlenet_v2:inception_4e/double3x3b",5.03316,0,10.2251,492.236,10.2308,491.963
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc128_ih2oh2kh1sh1dh0ph0_iw2ow2kw1sw1dw0pw0
perf,"googlenet_v2:loss2/conv",mb96ic1024ih2oc128oh2kh1n"googlenet_v2:loss2/conv",0.100663,0,3.21606,31.3001,3.22171,31.2453
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc352_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/1x1",mb96ic1024ih7oc352oh7kh1n"googlenet_v2:inception_5a/1x1",3.39109,0,10.1802,333.108,10.2167,331.916
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc192_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/3x3_reduce",mb96ic1024ih7oc192oh7kh1n"googlenet_v2:inception_5a/3x3_reduce",1.84969,0,5.94092,311.347,5.98274,309.171
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc320_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/3x3",mb96ic192ih7oc320oh7kh3ph1n"googlenet_v2:inception_5a/3x3",4.25853,0,4.698,906.456,4.70192,905.699
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc160_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/double3x3_reduce",mb96ic1024ih7oc160oh7kh1n"googlenet_v2:inception_5a/double3x3_reduce",1.54141,0,5.12793,300.59,5.14013,299.877
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic160oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/double3x3a",mb96ic160ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3a",2.48414,0,2.60205,954.686,2.60787,952.555
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic224oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5a/double3x3b",mb96ic224ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3b",3.4778,0,3.59399,967.67,3.59933,966.236
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic1024oc128_ih7oh7kh1sh1dh0ph0_iw7ow7kw1sw1dw0pw0
perf,"googlenet_v2:inception_5a/pool_proj",mb96ic1024ih7oc128oh7kh1n"googlenet_v2:inception_5a/pool_proj",1.23313,0,4.31104,286.039,4.32129,285.36
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb96_g1ic192oc224_ih7oh7kh3sh1dh0ph1_iw7ow7kw3sw1dw0pw1
perf,"googlenet_v2:inception_5b/double3x3a",mb96ic192ih7oc224oh7kh3ph1n"googlenet_v2:inception_5b/double3x3a",2.98097,0,3.59985,828.081,3.60461,826.989
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic3oc32_ih299oh149kh3sh2dh0ph0_iw299ow149kw3sw2dw0pw0
perf,"googlenet_v3:conv_conv2d",mb22ic3ih299oc32oh149kh3sh2n"googlenet_v3:conv_conv2d",0.843993,0,73.1479,11.5382,73.9605,11.4114
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic32oc32_ih149oh147kh3sh1dh0ph0_iw149ow147kw3sw1dw0pw0
perf,"googlenet_v3:conv_1_1_conv2d",mb22ic32ih149oc32oh147kh3n"googlenet_v3:conv_1_1_conv2d",8.76254,0,134.118,65.3346,134.997,64.9091
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic32oc64_ih147oh147kh3sh1dh0ph1_iw147ow147kw3sw1dw0pw1
perf,"googlenet_v3:conv_2_2_conv2d",mb22ic32ih147oc64oh147kh3ph1n"googlenet_v3:conv_2_2_conv2d",17.3665,0,148.904,116.629,149.983,115.79
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic64oc80_ih73oh73kh1sh1dh0ph0_iw73ow73kw1sw1dw0pw0
perf,"googlenet_v3:conv_3_3_conv2d",mb22ic64ih73oc80oh73kh1n"googlenet_v3:conv_3_3_conv2d",1.20052,0,5.92798,202.517,6.80992,176.29
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic80oc192_ih73oh71kh3sh1dh0ph0_iw73ow71kw3sw1dw0pw0
perf,"googlenet_v3:conv_4_4_conv2d",mb22ic80ih73oc192oh71kh3n"googlenet_v3:conv_4_4_conv2d",30.6622,0,123.782,247.711,124.857,245.578
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_conv_conv2d",mb22ic192ih35oc64oh35kh1n"googlenet_v3:mixed_conv_conv2d",0.662323,0,0.263916,2509.6,0.268293,2468.66
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_tower_conv_conv2d",mb22ic192ih35oc48oh35kh1n"googlenet_v3:mixed_tower_conv_conv2d",0.496742,0,0.236816,2097.58,0.240461,2065.8
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic48oc64_ih35oh35kh5sh1dh0ph2_iw35ow35kw5sw1dw0pw2
perf,"googlenet_v3:mixed_tower_conv_1_conv2d",mb22ic48ih35oc64oh35kh5ph2n"googlenet_v3:mixed_tower_conv_1_conv2d",3.86053,0,1.87085,2063.52,1.87728,2056.46
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic64oc96_ih35oh35kh3sh1dh0ph1_iw35ow35kw3sw1dw0pw1
perf,"googlenet_v3:mixed_tower_1_conv_1_conv2d",mb22ic64ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_1_conv2d",2.86799,0,1.17383,2443.28,1.18134,2427.76
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic96oc96_ih35oh35kh3sh1dh0ph1_iw35ow35kw3sw1dw0pw1
perf,"googlenet_v3:mixed_tower_1_conv_2_conv2d",mb22ic96ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_2_conv2d",4.30199,0,1.83789,2340.72,1.84499,2331.72
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc32_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_tower_2_conv_conv2d",mb22ic192ih35oc32oh35kh1n"googlenet_v3:mixed_tower_2_conv_conv2d",0.331162,0,0.162842,2033.64,0.166087,1993.9
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic256oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_1_conv_conv2d",mb22ic256ih35oc64oh35kh1n"googlenet_v3:mixed_1_conv_conv2d",0.883098,0,0.36792,2400.24,0.372492,2370.78
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic256oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_1_tower_conv_conv2d",mb22ic256ih35oc48oh35kh1n"googlenet_v3:mixed_1_tower_conv_conv2d",0.662323,0,0.317139,2088.43,0.320825,2064.44
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc64_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_2_conv_conv2d",mb22ic288ih35oc64oh35kh1n"googlenet_v3:mixed_2_conv_conv2d",0.993485,0,0.355957,2791.02,0.360317,2757.25
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc48_ih35oh35kh1sh1dh0ph0_iw35ow35kw1sw1dw0pw0
perf,"googlenet_v3:mixed_2_tower_conv_conv2d",mb22ic288ih35oc48oh35kh1n"googlenet_v3:mixed_2_tower_conv_conv2d",0.745114,0,0.316162,2356.75,0.320293,2326.35
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic288oc384_ih35oh17kh3sh2dh0ph0_iw35ow17kw3sw2dw0pw0
perf,"googlenet_v3:mixed_3_conv_conv2d",mb22ic288ih35oc384oh17kh3sh2n"googlenet_v3:mixed_3_conv_conv2d",12.6566,0,5.79199,2185.19,5.79991,2182.21
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic96oc96_ih35oh17kh3sh2dh0ph0_iw35ow17kw3sw2dw0pw0
perf,"googlenet_v3:mixed_3_tower_conv_2_conv2d",mb22ic96ih35oc96oh17kh3sh2n"googlenet_v3:mixed_3_tower_conv_2_conv2d",1.05472,0,0.642822,1640.76,0.646462,1631.52
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_conv_conv2d",mb22ic768ih17oc192oh17kh1n"googlenet_v3:mixed_4_conv_conv2d",1.87505,0,1.34277,1396.4,1.34563,1393.44
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc128_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_conv_conv2d",mb22ic768ih17oc128oh17kh1n"googlenet_v3:mixed_4_tower_conv_conv2d",1.25003,0,0.904053,1382.7,0.90748,1377.48
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc128_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_4_tower_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_conv_1_conv2d",1.31131,0,0.899902,1457.17,0.903243,1451.78
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_conv_2_conv2d",mb22ic128ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_conv_2_conv2d",1.96696,0,1.29297,1521.28,1.29621,1517.47
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc128_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",1.31131,0,0.906982,1445.79,0.910519,1440.18
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic128oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",mb22ic128ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",1.96696,0,1.28491,1530.82,1.28803,1527.11
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic768oc160_ih17oh17kh1sh1dh0ph0_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_conv_conv2d",mb22ic768ih17oc160oh17kh1n"googlenet_v3:mixed_5_tower_conv_conv2d",1.56254,0,1.12183,1392.86,1.12662,1386.92
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc160_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_5_tower_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_conv_1_conv2d",2.04892,0,1.15894,1767.93,1.16474,1759.13
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_conv_2_conv2d",mb22ic160ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_conv_2_conv2d",2.45871,0,1.36499,1801.26,1.37074,1793.71
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc160_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",2.04892,0,1.17114,1749.51,1.17577,1742.62
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic160oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",mb22ic160ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",2.45871,0,1.35596,1813.26,1.36225,1804.88
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh17kh1sh1dh0ph0_iw17ow17kw7sw1dw0pw3
perf,"googlenet_v3:mixed_7_tower_conv_1_conv2d",mb22ic192ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_7_tower_conv_1_conv2d",2.95045,0,1.66406,1773.04,1.66931,1767.47
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh17kh7sh1dh0ph3_iw17ow17kw1sw1dw0pw0
perf,"googlenet_v3:mixed_7_tower_conv_2_conv2d",mb22ic192ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_7_tower_conv_2_conv2d",2.95045,0,1.67285,1763.72,1.67861,1757.67
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc320_ih17oh8kh3sh2dh0ph0_iw17ow8kw3sw2dw0pw0
perf,"googlenet_v3:mixed_8_tower_conv_1_conv2d",mb22ic192ih17oc320oh8kh3sh2n"googlenet_v3:mixed_8_tower_conv_1_conv2d",1.55714,0,1.94189,801.864,1.94553,800.366
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic192oc192_ih17oh8kh3sh2dh0ph0_iw17ow8kw3sw2dw0pw0
perf,"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",mb22ic192ih17oc192oh8kh3sh2n"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",0.934281,0,1.19995,778.599,1.20351,776.295
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc320_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_conv_conv2d",mb22ic1280ih8oc320oh8kh1n"googlenet_v3:mixed_9_conv_conv2d",1.15343,0,2.65601,434.274,2.65817,433.92
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_conv_conv2d",mb22ic1280ih8oc384oh8kh1n"googlenet_v3:mixed_9_tower_conv_conv2d",1.38412,0,3.18799,434.167,3.19055,433.818
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic384oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw3sw1dw0pw1
perf,"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",mb22ic384ih8iw8oc384oh8ow8kh1kw3ph0pw1n"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",1.1419,0,2.00488,569.559,2.00827,568.598
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic384oc384_ih8oh8kh3sh1dh0ph1_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",mb22ic384ih8iw8oc384oh8ow8kh3kw1ph1pw0n"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",1.1419,0,2.00781,568.728,2.01105,567.811
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc448_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_1_conv_conv2d",mb22ic1280ih8oc448oh8kh1n"googlenet_v3:mixed_9_tower_1_conv_conv2d",1.61481,0,3.71777,434.348,3.72109,433.961
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic448oc384_ih8oh8kh3sh1dh0ph1_iw8ow8kw3sw1dw0pw1
perf,"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",mb22ic448ih8oc384oh8kh3ph1n"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",3.66359,0,5.3269,687.753,5.33878,686.223
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic1280oc192_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_9_tower_2_conv_conv2d",mb22ic1280ih8oc192oh8kh1n"googlenet_v3:mixed_9_tower_2_conv_conv2d",0.69206,0,1.59082,435.034,1.594,434.167
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc320_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_conv_conv2d",mb22ic2048ih8oc320oh8kh1n"googlenet_v3:mixed_10_conv_conv2d",1.84549,0,6.91699,266.806,6.93259,266.206
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc384_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_conv_conv2d",mb22ic2048ih8oc384oh8kh1n"googlenet_v3:mixed_10_tower_conv_conv2d",2.21459,0,8.32397,266.05,8.33672,265.643
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc448_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_1_conv_conv2d",mb22ic2048ih8oc448oh8kh1n"googlenet_v3:mixed_10_tower_1_conv_conv2d",2.58369,0,9.72705,265.619,9.74161,265.222
 conv-fwd:gemm:blas: prim convolution,gemm:blas,forward_training,fsrc:nchw fwei:goihw fbia:x fdst:nchw,alg:convolution_direct,mb22_g1ic2048oc192_ih8oh8kh1sh1dh0ph0_iw8ow8kw1sw1dw0pw0
perf,"googlenet_v3:mixed_10_tower_2_conv_conv2d",mb22ic2048ih8oc192oh8kh1n"googlenet_v3:mixed_10_tower_2_conv_conv2d",1.1073,0,4.11279,269.232,4.126,268.37
tests:169 passed:0 skipped:0 mistrusted:0 unimplemented:0 failed:0
total perf: min(ms):8877.66 avg(ms):8889.38
```


For comparison, here is a typical optimal output obtained for the host with an "Intel(R) Xeon(R) Gold 6126 CPU @ 2.60GHz" using the upstream version of MKL-DNN 0.16, followed by non-JIT results using GEMM using [this patch](https://github.com/intel/mkl-dnn/issues/406#issuecomment-462436957):
```bash
$ OMP_NUM_THREADS=48 build/tests/benchdnn/benchdnn --conv --mode=PERF --cfg=f32 --dir=FWD_B --batch=build/tests/benchdnn/inputs/conv_all
perf,"3d_unet:conv_8",mb1ic256id10ih11iw11oc512od8oh9ow9kd3kh3kw3n"3d_unet:conv_8",4.58647,0,1.80078,2546.93,1.95721,2343.37
perf,"alexnet:conv1",mb256ic3ih227oc96oh55kh11sh4n"alexnet:conv1",53.9726,0,19.5828,2756.13,20.1798,2674.58
perf,"alexnet:conv2",g2mb256ic96ih27oc256oh27kh5ph2n"alexnet:conv2",104.696,0,35.979,2909.92,36.9779,2831.32
perf,"alexnet:conv3",mb256ic256ih13oc384oh13kh3ph1n"alexnet:conv3",68.904,0,26.9019,2561.31,27.4349,2511.55
perf,"alexnet:conv4",g2mb256ic384ih13oc384oh13kh3ph1n"alexnet:conv4",51.678,0,20.2393,2553.36,20.6313,2504.83
perf,"alexnet:conv5",g2mb256ic384ih13oc256oh13kh3ph1n"alexnet:conv5",34.452,0,13.4841,2555,13.9218,2474.69
perf,"vgg_19:conv1_1",mb64ic3ih224oc64oh224kh3ph1n"vgg_19:conv1_1",11.0322,0,10.1436,1087.6,10.3523,1065.68
perf,"vgg_19:conv1_2",mb64ic64ih224oc64oh224kh3ph1n"vgg_19:conv1_2",235.353,0,85.2881,2759.5,86.375,2724.78
perf,"vgg_19:conv2_1",mb64ic64ih112oc128oh112kh3ph1n"vgg_19:conv2_1",116.975,0,42.283,2766.48,43.3539,2698.14
perf,"vgg_19:conv2_2",mb64ic128ih112oc128oh112kh3ph1n"vgg_19:conv2_2",233.95,0,84.8552,2757.05,85.8935,2723.72
perf,"vgg_19:conv3_1",mb64ic128ih56oc256oh56kh3ph1n"vgg_19:conv3_1",115.578,0,41.623,2776.78,42.6486,2710.01
perf,"vgg_19:conv3_2",mb64ic256ih56oc256oh56kh3ph1n"vgg_19:conv3_2",231.156,0,83.7966,2758.54,85.727,2696.43
perf,"vgg_19:conv4_1",mb64ic256ih28oc512oh28kh3ph1n"vgg_19:conv4_1",112.81,0,39.8928,2827.83,41.0768,2746.32
perf,"vgg_19:conv4_2",mb64ic512ih28oc512oh28kh3ph1n"vgg_19:conv4_2",225.62,0,82.1174,2747.53,83.3616,2706.52
perf,"vgg_19:conv5_1",mb64ic512ih14oc512oh14kh3ph1n"vgg_19:conv5_1",53.6871,0,19.0273,2821.58,19.4769,2756.44
perf,"resnet_50:conv1",mb50ic3ih224oc64oh112kh7sh2ph3n"resnet_50:conv1",11.6215,0,4.39233,2645.85,4.62225,2514.24
perf,"resnet_50:res2a_branch1",mb50ic64ih56oc256oh56kh1n"resnet_50:res2a_branch1",5.13802,0,2.37842,2160.27,2.47309,2077.57
perf,"resnet_50:res2a_branch2a",mb50ic64ih56oc64oh56kh1n"resnet_50:res2a_branch2a",1.28451,0,0.734619,1748.53,0.802173,1601.28
perf,"resnet_50:res2a_branch2b",mb50ic64ih56oc64oh56kh3ph1n"resnet_50:res2a_branch2b",11.2869,0,4.00366,2819.15,4.18717,2695.6
perf,"resnet_50:res2b_branch2a",mb50ic256ih56oc64oh56kh1n"resnet_50:res2b_branch2a",5.13802,0,2.25439,2279.11,2.39203,2147.97
perf,"resnet_50:res3a_branch1",mb50ic256ih56oc512oh28kh1sh2n"resnet_50:res3a_branch1",10.276,0,4.09937,2506.74,4.27534,2403.56
perf,"resnet_50:res3a_branch2a",mb50ic256ih56oc128oh28kh1sh2n"resnet_50:res3a_branch2a",2.56901,0,1.27393,2016.61,1.35322,1898.44
perf,"resnet_50:res3a_branch2b",mb50ic128ih28oc128oh28kh3ph1n"resnet_50:res3a_branch2b",11.0166,0,3.82349,2881.3,3.97549,2771.13
perf,"resnet_50:res3a_branch2c",mb50ic128ih28oc512oh28kh1n"resnet_50:res3a_branch2c",5.13802,0,2.10254,2443.72,2.16688,2371.16
perf,"resnet_50:res3b_branch2a",mb50ic512ih28oc128oh28kh1n"resnet_50:res3b_branch2a",5.13802,0,2.59741,1978.13,2.75235,1866.78
perf,"resnet_50:res4a_branch1",mb50ic512ih28oc1024oh14kh1sh2n"resnet_50:res4a_branch1",10.276,0,4.21118,2440.18,4.35825,2357.84
perf,"resnet_50:res4a_branch2a",mb50ic512ih28oc256oh14kh1sh2n"resnet_50:res4a_branch2a",2.56901,0,1.07446,2390.97,1.14707,2239.63
perf,"resnet_50:res4a_branch2b",mb50ic256ih14oc256oh14kh3ph1n"resnet_50:res4a_branch2b",10.4858,0,3.73071,2810.66,3.85123,2722.71
perf,"resnet_50:res4a_branch2c",mb50ic256ih14oc1024oh14kh1n"resnet_50:res4a_branch2c",5.13802,0,1.83936,2793.38,1.95386,2629.68
perf,"resnet_50:res4b_branch2a",mb50ic1024ih14oc256oh14kh1n"resnet_50:res4b_branch2a",5.13802,0,1.92114,2674.46,2.01689,2547.5
perf,"resnet_50:res5a_branch1",mb50ic1024ih14oc2048oh7kh1sh2n"resnet_50:res5a_branch1",10.276,0,4.26245,2410.83,4.44465,2312
perf,"resnet_50:res5a_branch2a",mb50ic1024ih14oc512oh7kh1sh2n"resnet_50:res5a_branch2a",2.56901,0,1.24878,2057.22,1.35083,1901.81
perf,"resnet_50:res5a_branch2b",mb50ic512ih7oc512oh7kh3ph1n"resnet_50:res5a_branch2b",9.4634,0,4.02246,2352.64,4.16851,2270.21
perf,"resnet_50:res5a_branch2c",mb50ic512ih7oc2048oh7kh1n"resnet_50:res5a_branch2c",5.13802,0,1.95679,2625.74,2.04304,2514.88
perf,"resnet_50:res5b_branch2a",mb50ic2048ih7oc512oh7kh1n"resnet_50:res5b_branch2a",5.13802,0,2.03296,2527.36,2.12921,2413.12
perf,"googlenet_v1:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v1:conv1/7x7_s2",22.3132,0,8.29224,2690.85,8.62378,2587.4
perf,"googlenet_v1:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v1:conv2/3x3_reduce",2.46625,0,1.21924,2022.78,1.30526,1889.47
perf,"googlenet_v1:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v1:conv2/3x3",65.0128,0,22.4937,2890.27,23.5727,2757.97
perf,"googlenet_v1:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v1:inception_3a/1x1",1.84969,0,0.759033,2436.9,0.840138,2201.65
perf,"googlenet_v1:inception_3a/3x3_reduce",mb96ic192ih28oc96oh28kh1n"googlenet_v1:inception_3a/3x3_reduce",2.77453,0,1.09497,2533.89,1.18505,2341.28
perf,"googlenet_v1:inception_3a/3x3",mb96ic96ih28oc128oh28kh3ph1n"googlenet_v1:inception_3a/3x3",15.8639,0,5.44946,2911.1,5.69197,2787.07
perf,"googlenet_v1:inception_3a/5x5_reduce",mb96ic192ih28oc16oh28kh1n"googlenet_v1:inception_3a/5x5_reduce",0.462422,0,0.251221,1840.7,0.290742,1590.49
perf,"googlenet_v1:inception_3a/5x5",mb96ic16ih28oc32oh28kh5ph2n"googlenet_v1:inception_3a/5x5",1.76515,0,0.597656,2953.45,0.632904,2788.97
perf,"googlenet_v1:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v1:inception_3a/pool_proj",0.924844,0,0.40625,2276.54,0.450893,2051.14
perf,"googlenet_v1:inception_3b/1x1",mb96ic256ih28oc128oh28kh1n"googlenet_v1:inception_3b/1x1",4.9325,0,1.86255,2648.25,2.02354,2437.56
perf,"googlenet_v1:inception_3b/3x3",mb96ic128ih28oc192oh28kh3ph1n"googlenet_v1:inception_3b/3x3",31.7278,0,10.9727,2891.53,11.348,2795.89
perf,"googlenet_v1:inception_3b/5x5_reduce",mb96ic256ih28oc32oh28kh1n"googlenet_v1:inception_3b/5x5_reduce",1.23313,0,0.628662,1961.51,0.695423,1773.2
perf,"googlenet_v1:inception_3b/5x5",mb96ic32ih28oc96oh28kh5ph2n"googlenet_v1:inception_3b/5x5",10.5909,0,3.54395,2988.44,3.68544,2873.71
perf,"googlenet_v1:inception_3b/pool_proj",mb96ic256ih28oc64oh28kh1n"googlenet_v1:inception_3b/pool_proj",2.46625,0,1.03809,2375.77,1.14058,2162.28
perf,"googlenet_v1:inception_4a/1x1",mb96ic480ih14oc192oh14kh1n"googlenet_v1:inception_4a/1x1",3.46817,0,1.09546,3165.95,1.17925,2940.99
perf,"googlenet_v1:inception_4a/3x3_reduce",mb96ic480ih14oc96oh14kh1n"googlenet_v1:inception_4a/3x3_reduce",1.73408,0,0.549805,3154,0.595968,2909.69
perf,"googlenet_v1:inception_4a/3x3",mb96ic96ih14oc208oh14kh3ph1n"googlenet_v1:inception_4a/3x3",6.13417,0,2.13623,2871.49,2.2544,2720.98
perf,"googlenet_v1:inception_4a/5x5_reduce",mb96ic480ih14oc16oh14kh1n"googlenet_v1:inception_4a/5x5_reduce",0.289014,0,0.131836,2192.22,0.147847,1954.81
perf,"googlenet_v1:inception_4a/5x5",mb96ic16ih14oc48oh14kh5ph2n"googlenet_v1:inception_4a/5x5",0.60398,0,0.224121,2694.88,0.239386,2523.04
perf,"googlenet_v1:inception_4a/pool_proj",mb96ic480ih14oc64oh14kh1n"googlenet_v1:inception_4a/pool_proj",1.15606,0,0.394287,2932.01,0.423829,2727.65
perf,"googlenet_v1:loss1/conv",mb96ic512ih4oc128oh4kh1n"googlenet_v1:loss1/conv",0.201327,0,0.0773926,2601.37,0.0864073,2329.97
perf,"googlenet_v1:inception_4b/1x1",mb96ic512ih14oc160oh14kh1n"googlenet_v1:inception_4b/1x1",3.08281,0,0.986572,3124.77,1.05838,2912.78
perf,"googlenet_v1:inception_4b/3x3_reduce",mb96ic512ih14oc112oh14kh1n"googlenet_v1:inception_4b/3x3_reduce",2.15797,0,0.702637,3071.24,0.754947,2858.44
perf,"googlenet_v1:inception_4b/3x3",mb96ic112ih14oc224oh14kh3ph1n"googlenet_v1:inception_4b/3x3",7.70703,0,2.68213,2873.48,2.8265,2726.71
perf,"googlenet_v1:inception_4b/5x5_reduce",mb96ic512ih14oc24oh14kh1n"googlenet_v1:inception_4b/5x5_reduce",0.462422,0,0.220703,2095.22,0.241668,1913.46
perf,"googlenet_v1:inception_4b/5x5",mb96ic24ih14oc64oh14kh5ph2n"googlenet_v1:inception_4b/5x5",1.20796,0,0.579102,2085.92,0.610195,1979.63
perf,"googlenet_v1:inception_4b/pool_proj",mb96ic512ih14oc64oh14kh1n"googlenet_v1:inception_4b/pool_proj",1.23313,0,0.427734,2882.92,0.463948,2657.9
perf,"googlenet_v1:inception_4c/1x1",mb96ic512ih14oc128oh14kh1n"googlenet_v1:inception_4c/1x1",2.46625,0,0.794922,3102.51,0.859037,2870.95
perf,"googlenet_v1:inception_4c/3x3",mb96ic128ih14oc256oh14kh3ph1n"googlenet_v1:inception_4c/3x3",10.0663,0,3.58105,2811,3.69829,2721.89
perf,"googlenet_v1:inception_4d/3x3_reduce",mb96ic512ih14oc144oh14kh1n"googlenet_v1:inception_4d/3x3_reduce",2.77453,0,0.909424,3050.87,0.975455,2844.35
perf,"googlenet_v1:inception_4d/3x3",mb96ic144ih14oc288oh14kh3ph1n"googlenet_v1:inception_4d/3x3",12.7402,0,4.43091,2875.3,4.60853,2764.48
perf,"googlenet_v1:inception_4d/5x5_reduce",mb96ic512ih14oc32oh14kh1n"googlenet_v1:inception_4d/5x5_reduce",0.616563,0,0.220703,2793.63,0.240357,2565.19
perf,"googlenet_v1:inception_4d/5x5",mb96ic32ih14oc64oh14kh5ph2n"googlenet_v1:inception_4d/5x5",1.61061,0,0.580078,2776.54,0.609492,2642.55
perf,"googlenet_v1:loss2/conv",mb96ic528ih4oc128oh4kh1n"googlenet_v1:loss2/conv",0.207618,0,0.0791016,2624.7,0.089538,2318.77
perf,"googlenet_v1:inception_4e/1x1",mb96ic528ih14oc256oh14kh1n"googlenet_v1:inception_4e/1x1",5.08664,0,1.64526,3091.69,1.7656,2880.97
perf,"googlenet_v1:inception_4e/3x3_reduce",mb96ic528ih14oc160oh14kh1n"googlenet_v1:inception_4e/3x3_reduce",3.17915,0,1.01074,3145.36,1.0858,2927.92
perf,"googlenet_v1:inception_4e/3x3",mb96ic160ih14oc320oh14kh3ph1n"googlenet_v1:inception_4e/3x3",15.7286,0,5.47949,2870.46,5.96425,2637.15
perf,"googlenet_v1:inception_4e/5x5_reduce",mb96ic528ih14oc32oh14kh1n"googlenet_v1:inception_4e/5x5_reduce",0.63583,0,0.226562,2806.42,0.250932,2533.88
perf,"googlenet_v1:inception_4e/5x5",mb96ic32ih14oc128oh14kh5ph2n"googlenet_v1:inception_4e/5x5",3.22123,0,1.15479,2789.46,1.1977,2689.5
perf,"googlenet_v1:inception_4e/pool_proj",mb96ic528ih14oc128oh14kh1n"googlenet_v1:inception_4e/pool_proj",2.54332,0,0.810303,3138.73,0.876822,2900.61
perf,"googlenet_v1:inception_5a/1x1",mb96ic832ih7oc256oh7kh1n"googlenet_v1:inception_5a/1x1",2.00383,0,0.666504,3006.48,0.715783,2799.49
perf,"googlenet_v1:inception_5a/3x3_reduce",mb96ic832ih7oc160oh7kh1n"googlenet_v1:inception_5a/3x3_reduce",1.25239,0,0.427002,2932.99,0.462415,2708.37
perf,"googlenet_v1:inception_5a/3x3",mb96ic160ih7oc320oh7kh3ph1n"googlenet_v1:inception_5a/3x3",3.54877,0,1.45264,2442.99,1.51267,2346.03
perf,"googlenet_v1:inception_5a/5x5_reduce",mb96ic832ih7oc32oh7kh1n"googlenet_v1:inception_5a/5x5_reduce",0.250479,0,0.0991211,2527,0.11163,2243.83
perf,"googlenet_v1:inception_5a/5x5",mb96ic32ih7oc128oh7kh5ph2n"googlenet_v1:inception_5a/5x5",0.661389,0,0.293701,2251.91,0.315438,2096.73
perf,"googlenet_v1:inception_5a/pool_proj",mb96ic832ih7oc128oh7kh1n"googlenet_v1:inception_5a/pool_proj",1.00191,0,0.34082,2939.71,0.370821,2701.88
perf,"googlenet_v1:inception_5b/1x1",mb96ic832ih7oc384oh7kh1n"googlenet_v1:inception_5b/1x1",3.00574,0,1.10229,2726.8,1.18036,2546.46
perf,"googlenet_v1:inception_5b/3x3_reduce",mb96ic832ih7oc192oh7kh1n"googlenet_v1:inception_5b/3x3_reduce",1.50287,0,0.494629,3038.38,0.534385,2812.34
perf,"googlenet_v1:inception_5b/3x3",mb96ic192ih7oc384oh7kh3ph1n"googlenet_v1:inception_5b/3x3",5.11024,0,2.11548,2415.64,2.17858,2345.67
perf,"googlenet_v1:inception_5b/5x5_reduce",mb96ic832ih7oc48oh7kh1n"googlenet_v1:inception_5b/5x5_reduce",0.375718,0,0.132812,2828.93,0.147966,2539.22
perf,"googlenet_v1:inception_5b/5x5",mb96ic48ih7oc128oh7kh5ph2n"googlenet_v1:inception_5b/5x5",0.992084,0,0.432861,2291.92,0.457077,2170.5
perf,"googlenet_v2:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v2:conv1/7x7_s2",22.3132,0,8.29077,2691.33,8.66181,2576.04
perf,"googlenet_v2:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v2:conv2/3x3_reduce",2.46625,0,1.29907,1898.47,1.38019,1786.9
perf,"googlenet_v2:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v2:conv2/3x3",65.0128,0,22.4756,2892.59,23.9444,2715.16
perf,"googlenet_v2:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v2:inception_3a/1x1",1.84969,0,0.756592,2444.76,0.838486,2205.98
perf,"googlenet_v2:inception_3a/3x3",mb96ic64ih28oc64oh28kh3ph1n"googlenet_v2:inception_3a/3x3",5.28797,0,1.8103,2921.04,1.90114,2781.47
perf,"googlenet_v2:inception_3a/double3x3a",mb96ic64ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3a",7.93195,0,2.72266,2913.31,2.88752,2746.98
perf,"googlenet_v2:inception_3a/double3x3b",mb96ic96ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3b",11.8979,0,4.09058,2908.62,4.28373,2777.47
perf,"googlenet_v2:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v2:inception_3a/pool_proj",0.924844,0,0.39502,2341.26,0.451212,2049.69
perf,"googlenet_v2:inception_3b/1x1",mb96ic256ih28oc64oh28kh1n"googlenet_v2:inception_3b/1x1",2.46625,0,1.03003,2394.35,1.13847,2166.29
perf,"googlenet_v2:inception_3c/3x3_reduce",mb96ic320ih28oc128oh28kh1n"googlenet_v2:inception_3c/3x3_reduce",6.16563,0,2.45605,2510.38,2.60053,2370.92
perf,"googlenet_v2:inception_3c/3x3",mb96ic128ih28oc160oh14kh3sh2ph1n"googlenet_v2:inception_3c/3x3",6.60996,0,3.04346,2171.86,3.1616,2090.7
perf,"googlenet_v2:inception_3c/double3x3_reduce",mb96ic320ih28oc64oh28kh1n"googlenet_v2:inception_3c/double3x3_reduce",3.08281,0,1.4126,2182.37,1.54905,1990.13
perf,"googlenet_v2:inception_3c/double3x3b",mb96ic96ih28oc96oh14kh3sh2ph1n"googlenet_v2:inception_3c/double3x3b",2.97448,0,1.15894,2566.56,1.22627,2425.64
perf,"googlenet_v2:loss1/conv",mb96ic576ih4oc128oh4kh1n"googlenet_v2:loss1/conv",0.226492,0,0.0856934,2643.06,0.0966251,2344.03
perf,"googlenet_v2:inception_4a/1x1",mb96ic576ih14oc224oh14kh1n"googlenet_v2:inception_4a/1x1",4.85543,0,1.56006,3112.34,1.69229,2869.15
perf,"googlenet_v2:inception_4a/3x3_reduce",mb96ic576ih14oc64oh14kh1n"googlenet_v2:inception_4a/3x3_reduce",1.38727,0,0.486816,2849.67,0.536677,2584.92
perf,"googlenet_v2:inception_4a/3x3",mb96ic64ih14oc96oh14kh3ph1n"googlenet_v2:inception_4a/3x3",1.88744,0,0.671387,2811.25,0.712472,2649.14
perf,"googlenet_v2:inception_4a/double3x3_reduce",mb96ic576ih14oc96oh14kh1n"googlenet_v2:inception_4a/double3x3_reduce",2.0809,0,0.676758,3074.81,0.733927,2835.3
perf,"googlenet_v2:inception_4a/double3x3a",mb96ic96ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3a",3.77487,0,1.33472,2828.22,1.40433,2688.02
perf,"googlenet_v2:inception_4a/double3x3b",mb96ic128ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3b",5.03316,0,1.78003,2827.57,1.85762,2709.47
perf,"googlenet_v2:inception_4a/pool_proj",mb96ic576ih14oc128oh14kh1n"googlenet_v2:inception_4a/pool_proj",2.77453,0,0.896484,3094.9,0.965694,2873.1
perf,"googlenet_v2:inception_4b/1x1",mb96ic576ih14oc192oh14kh1n"googlenet_v2:inception_4b/1x1",4.1618,0,1.33521,3116.97,1.44895,2872.28
perf,"googlenet_v2:inception_4c/1x1",mb96ic576ih14oc160oh14kh1n"googlenet_v2:inception_4c/1x1",3.46817,0,1.11206,3118.68,1.19563,2900.7
perf,"googlenet_v2:inception_4c/3x3",mb96ic128ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/3x3",6.29146,0,2.19116,2871.29,2.29624,2739.9
perf,"googlenet_v2:inception_4c/double3x3b",mb96ic160ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/double3x3b",7.86432,0,2.73535,2875.07,2.8622,2747.65
perf,"googlenet_v2:inception_4d/3x3",mb96ic128ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/3x3",7.54975,0,2.67163,2825.89,2.81296,2683.91
perf,"googlenet_v2:inception_4d/double3x3a",mb96ic160ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3a",9.43718,0,3.35156,2815.76,3.4936,2701.28
perf,"googlenet_v2:inception_4d/double3x3b",mb96ic192ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3b",11.3246,0,4.03198,2808.7,4.17154,2714.73
perf,"googlenet_v2:inception_4e/3x3",mb96ic128ih14oc192oh7kh3sh2ph1n"googlenet_v2:inception_4e/3x3",1.88744,0,0.827148,2281.86,0.884731,2133.34
perf,"googlenet_v2:inception_4e/double3x3a",mb96ic192ih14oc256oh14kh3ph1n"googlenet_v2:inception_4e/double3x3a",15.0995,0,5.37134,2811.12,5.55512,2718.12
perf,"googlenet_v2:inception_4e/double3x3b",mb96ic256ih14oc256oh7kh3sh2ph1n"googlenet_v2:inception_4e/double3x3b",5.03316,0,2.46338,2043.2,2.57201,1956.9
perf,"googlenet_v2:loss2/conv",mb96ic1024ih2oc128oh2kh1n"googlenet_v2:loss2/conv",0.100663,0,0.0493164,2041.17,0.0582912,1726.9
perf,"googlenet_v2:inception_5a/1x1",mb96ic1024ih7oc352oh7kh1n"googlenet_v2:inception_5a/1x1",3.39109,0,1.43774,2358.62,1.49975,2261.11
perf,"googlenet_v2:inception_5a/3x3_reduce",mb96ic1024ih7oc192oh7kh1n"googlenet_v2:inception_5a/3x3_reduce",1.84969,0,0.622803,2969.94,0.669886,2761.2
perf,"googlenet_v2:inception_5a/3x3",mb96ic192ih7oc320oh7kh3ph1n"googlenet_v2:inception_5a/3x3",4.25853,0,1.71753,2479.45,1.79592,2371.22
perf,"googlenet_v2:inception_5a/double3x3_reduce",mb96ic1024ih7oc160oh7kh1n"googlenet_v2:inception_5a/double3x3_reduce",1.54141,0,0.529053,2913.52,0.623373,2472.69
perf,"googlenet_v2:inception_5a/double3x3a",mb96ic160ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3a",2.48414,0,1.02344,2427.25,1.07303,2315.07
perf,"googlenet_v2:inception_5a/double3x3b",mb96ic224ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3b",3.4778,0,1.42725,2436.72,1.48442,2342.87
perf,"googlenet_v2:inception_5a/pool_proj",mb96ic1024ih7oc128oh7kh1n"googlenet_v2:inception_5a/pool_proj",1.23313,0,0.419189,2941.69,0.455032,2709.98
perf,"googlenet_v2:inception_5b/double3x3a",mb96ic192ih7oc224oh7kh3ph1n"googlenet_v2:inception_5b/double3x3a",2.98097,0,1.20996,2463.69,1.26254,2361.09
perf,"googlenet_v3:conv_conv2d",mb22ic3ih299oc32oh149kh3sh2n"googlenet_v3:conv_conv2d",0.843993,0,0.661865,1275.17,0.728226,1158.97
perf,"googlenet_v3:conv_1_1_conv2d",mb22ic32ih149oc32oh147kh3n"googlenet_v3:conv_1_1_conv2d",8.76254,0,3.33398,2628.25,3.5068,2498.73
perf,"googlenet_v3:conv_2_2_conv2d",mb22ic32ih147oc64oh147kh3ph1n"googlenet_v3:conv_2_2_conv2d",17.3665,0,6.02148,2884.09,6.2662,2771.45
perf,"googlenet_v3:conv_3_3_conv2d",mb22ic64ih73oc80oh73kh1n"googlenet_v3:conv_3_3_conv2d",1.20052,0,0.458252,2619.78,0.526186,2281.55
perf,"googlenet_v3:conv_4_4_conv2d",mb22ic80ih73oc192oh71kh3n"googlenet_v3:conv_4_4_conv2d",30.6622,0,10.8503,2825.92,11.1901,2740.12
perf,"googlenet_v3:mixed_conv_conv2d",mb22ic192ih35oc64oh35kh1n"googlenet_v3:mixed_conv_conv2d",0.662323,0,0.234619,2822.97,0.256477,2582.39
perf,"googlenet_v3:mixed_tower_conv_conv2d",mb22ic192ih35oc48oh35kh1n"googlenet_v3:mixed_tower_conv_conv2d",0.496742,0,0.172852,2873.81,0.189457,2621.93
perf,"googlenet_v3:mixed_tower_conv_1_conv2d",mb22ic48ih35oc64oh35kh5ph2n"googlenet_v3:mixed_tower_conv_1_conv2d",3.86053,0,1.37598,2805.67,1.42161,2715.61
perf,"googlenet_v3:mixed_tower_1_conv_1_conv2d",mb22ic64ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_1_conv2d",2.86799,0,1.03687,2766.02,1.0835,2646.97
perf,"googlenet_v3:mixed_tower_1_conv_2_conv2d",mb22ic96ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_2_conv2d",4.30199,0,1.54736,2780.21,1.60149,2686.24
perf,"googlenet_v3:mixed_tower_2_conv_conv2d",mb22ic192ih35oc32oh35kh1n"googlenet_v3:mixed_tower_2_conv_conv2d",0.331162,0,0.124756,2654.48,0.136654,2423.35
perf,"googlenet_v3:mixed_1_conv_conv2d",mb22ic256ih35oc64oh35kh1n"googlenet_v3:mixed_1_conv_conv2d",0.883098,0,0.315918,2795.34,0.344494,2563.47
perf,"googlenet_v3:mixed_1_tower_conv_conv2d",mb22ic256ih35oc48oh35kh1n"googlenet_v3:mixed_1_tower_conv_conv2d",0.662323,0,0.248047,2670.15,0.267708,2474.05
perf,"googlenet_v3:mixed_2_conv_conv2d",mb22ic288ih35oc64oh35kh1n"googlenet_v3:mixed_2_conv_conv2d",0.993485,0,0.363525,2732.92,0.397255,2500.87
perf,"googlenet_v3:mixed_2_tower_conv_conv2d",mb22ic288ih35oc48oh35kh1n"googlenet_v3:mixed_2_tower_conv_conv2d",0.745114,0,0.276611,2693.72,0.296131,2516.16
perf,"googlenet_v3:mixed_3_conv_conv2d",mb22ic288ih35oc384oh17kh3sh2n"googlenet_v3:mixed_3_conv_conv2d",12.6566,0,4.89062,2587.93,5.12112,2471.45
perf,"googlenet_v3:mixed_3_tower_conv_2_conv2d",mb22ic96ih35oc96oh17kh3sh2n"googlenet_v3:mixed_3_tower_conv_2_conv2d",1.05472,0,0.42041,2508.78,0.445019,2370.05
perf,"googlenet_v3:mixed_4_conv_conv2d",mb22ic768ih17oc192oh17kh1n"googlenet_v3:mixed_4_conv_conv2d",1.87505,0,0.699707,2679.77,0.737422,2542.71
perf,"googlenet_v3:mixed_4_tower_conv_conv2d",mb22ic768ih17oc128oh17kh1n"googlenet_v3:mixed_4_tower_conv_conv2d",1.25003,0,0.462646,2701.92,0.49754,2512.43
perf,"googlenet_v3:mixed_4_tower_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_conv_1_conv2d",1.31131,0,0.467529,2804.77,0.494441,2652.11
perf,"googlenet_v3:mixed_4_tower_conv_2_conv2d",mb22ic128ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_conv_2_conv2d",1.96696,0,0.748047,2629.47,0.781495,2516.92
perf,"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",1.31131,0,0.47998,2732.01,0.510889,2566.72
perf,"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",mb22ic128ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",1.96696,0,0.693359,2836.86,0.730766,2691.65
perf,"googlenet_v3:mixed_5_tower_conv_conv2d",mb22ic768ih17oc160oh17kh1n"googlenet_v3:mixed_5_tower_conv_conv2d",1.56254,0,0.575439,2715.39,0.61284,2549.67
perf,"googlenet_v3:mixed_5_tower_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_conv_1_conv2d",2.04892,0,0.719727,2846.81,0.761442,2690.85
perf,"googlenet_v3:mixed_5_tower_conv_2_conv2d",mb22ic160ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_conv_2_conv2d",2.45871,0,0.935791,2627.41,0.983379,2500.26
perf,"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",2.04892,0,0.771973,2654.14,0.812765,2520.93
perf,"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",mb22ic160ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",2.45871,0,0.863037,2848.9,0.906048,2713.66
perf,"googlenet_v3:mixed_7_tower_conv_1_conv2d",mb22ic192ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_7_tower_conv_1_conv2d",2.95045,0,1.03833,2841.53,1.09153,2703.03
perf,"googlenet_v3:mixed_7_tower_conv_2_conv2d",mb22ic192ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_7_tower_conv_2_conv2d",2.95045,0,1.12915,2612.98,1.16724,2527.7
perf,"googlenet_v3:mixed_8_tower_conv_1_conv2d",mb22ic192ih17oc320oh8kh3sh2n"googlenet_v3:mixed_8_tower_conv_1_conv2d",1.55714,0,0.685791,2270.57,0.729609,2134.21
perf,"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",mb22ic192ih17oc192oh8kh3sh2n"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",0.934281,0,0.409424,2281.94,0.438731,2129.51
perf,"googlenet_v3:mixed_9_conv_conv2d",mb22ic1280ih8oc320oh8kh1n"googlenet_v3:mixed_9_conv_conv2d",1.15343,0,0.436279,2643.8,0.464418,2483.61
perf,"googlenet_v3:mixed_9_tower_conv_conv2d",mb22ic1280ih8oc384oh8kh1n"googlenet_v3:mixed_9_tower_conv_conv2d",1.38412,0,0.499023,2773.66,0.532341,2600.07
perf,"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",mb22ic384ih8iw8oc384oh8ow8kh1kw3ph0pw1n"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",1.1419,0,0.464844,2456.52,0.496546,2299.69
perf,"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",mb22ic384ih8iw8oc384oh8ow8kh3kw1ph1pw0n"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",1.1419,0,0.420166,2717.73,0.454612,2511.81
perf,"googlenet_v3:mixed_9_tower_1_conv_conv2d",mb22ic1280ih8oc448oh8kh1n"googlenet_v3:mixed_9_tower_1_conv_conv2d",1.61481,0,0.609131,2651,0.645617,2501.19
perf,"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",mb22ic448ih8oc384oh8kh3ph1n"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",3.66359,0,1.46924,2493.53,1.52728,2398.77
perf,"googlenet_v3:mixed_9_tower_2_conv_conv2d",mb22ic1280ih8oc192oh8kh1n"googlenet_v3:mixed_9_tower_2_conv_conv2d",0.69206,0,0.26709,2591.11,0.291709,2372.44
perf,"googlenet_v3:mixed_10_conv_conv2d",mb22ic2048ih8oc320oh8kh1n"googlenet_v3:mixed_10_conv_conv2d",1.84549,0,0.691162,2670.13,0.72955,2529.63
perf,"googlenet_v3:mixed_10_tower_conv_conv2d",mb22ic2048ih8oc384oh8kh1n"googlenet_v3:mixed_10_tower_conv_conv2d",2.21459,0,0.803467,2756.3,0.848837,2608.97
perf,"googlenet_v3:mixed_10_tower_1_conv_conv2d",mb22ic2048ih8oc448oh8kh1n"googlenet_v3:mixed_10_tower_1_conv_conv2d",2.58369,0,1.01489,2545.78,1.0689,2417.16
perf,"googlenet_v3:mixed_10_tower_2_conv_conv2d",mb22ic2048ih8oc192oh8kh1n"googlenet_v3:mixed_10_tower_2_conv_conv2d",1.1073,0,0.425049,2605.1,0.457167,2422.08
tests:169 passed:0 skipped:0 mistrusted:0 unimplemented:0 failed:0
total perf: min(ms):901.349 avg(ms):929.201


$ OMP_NUM_THREADS=48 build-nojit/tests/benchdnn/benchdnn --conv --mode=PERF --cfg=f32 --dir=FWD_B --batch=build-nojit/tests/benchdnn/inputs/conv_all
perf,"3d_unet:conv_8",mb1ic256id10ih11iw11oc512od8oh9ow9kd3kh3kw3n"3d_unet:conv_8",4.58647,0,9.63403,476.07,11.3262,404.942
perf,"alexnet:conv1",mb256ic3ih227oc96oh55kh11sh4n"alexnet:conv1",53.9726,0,56.1121,961.871,58.3481,925.01
perf,"alexnet:conv2",g2mb256ic96ih27oc256oh27kh5ph2n"alexnet:conv2",104.696,0,89.1956,1173.78,89.8726,1164.94
perf,"alexnet:conv3",mb256ic256ih13oc384oh13kh3ph1n"alexnet:conv3",68.904,0,38.7163,1779.72,38.9247,1770.19
perf,"alexnet:conv4",g2mb256ic384ih13oc384oh13kh3ph1n"alexnet:conv4",51.678,0,33.3704,1548.62,33.8554,1526.44
perf,"alexnet:conv5",g2mb256ic384ih13oc256oh13kh3ph1n"alexnet:conv5",34.452,0,24.9573,1380.44,25.6932,1340.9
perf,"vgg_19:conv1_1",mb64ic3ih224oc64oh224kh3ph1n"vgg_19:conv1_1",11.0322,0,882.918,12.4951,1089.36,10.1272
perf,"vgg_19:conv1_2",mb64ic64ih224oc64oh224kh3ph1n"vgg_19:conv1_2",235.353,0,1628.06,144.56,1737.92,135.422
perf,"vgg_19:conv2_1",mb64ic64ih112oc128oh112kh3ph1n"vgg_19:conv2_1",116.975,0,109.416,1069.08,121.815,960.268
perf,"vgg_19:conv2_2",mb64ic128ih112oc128oh112kh3ph1n"vgg_19:conv2_2",233.95,0,200.399,1167.42,214.527,1090.54
perf,"vgg_19:conv3_1",mb64ic128ih56oc256oh56kh3ph1n"vgg_19:conv3_1",115.578,0,97.644,1183.67,107.533,1074.82
perf,"vgg_19:conv3_2",mb64ic256ih56oc256oh56kh3ph1n"vgg_19:conv3_2",231.156,0,186.931,1236.59,190.307,1214.65
perf,"vgg_19:conv4_1",mb64ic256ih28oc512oh28kh3ph1n"vgg_19:conv4_1",112.81,0,69.4663,1623.95,83.1399,1356.87
perf,"vgg_19:conv4_2",mb64ic512ih28oc512oh28kh3ph1n"vgg_19:conv4_2",225.62,0,138.341,1630.9,144.749,1558.7
perf,"vgg_19:conv5_1",mb64ic512ih14oc512oh14kh3ph1n"vgg_19:conv5_1",53.6871,0,35.5879,1508.58,41.1524,1304.59
perf,"resnet_50:conv1",mb50ic3ih224oc64oh112kh7sh2ph3n"resnet_50:conv1",11.6215,0,24.8118,468.385,25.184,461.462
perf,"resnet_50:res2a_branch1",mb50ic64ih56oc256oh56kh1n"resnet_50:res2a_branch1",5.13802,0,7.0542,728.364,7.29218,704.593
perf,"resnet_50:res2a_branch2a",mb50ic64ih56oc64oh56kh1n"resnet_50:res2a_branch2a",1.28451,0,1.53735,835.53,1.61327,796.212
perf,"resnet_50:res2a_branch2b",mb50ic64ih56oc64oh56kh3ph1n"resnet_50:res2a_branch2b",11.2869,0,21.4153,527.051,21.5889,522.813
perf,"resnet_50:res2b_branch2a",mb50ic256ih56oc64oh56kh1n"resnet_50:res2b_branch2a",5.13802,0,4.21338,1219.45,4.29295,1196.85
perf,"resnet_50:res3a_branch1",mb50ic256ih56oc512oh28kh1sh2n"resnet_50:res3a_branch1",10.276,0,8.71289,1179.41,8.87509,1157.85
perf,"resnet_50:res3a_branch2a",mb50ic256ih56oc128oh28kh1sh2n"resnet_50:res3a_branch2a",2.56901,0,3.80493,675.179,3.9296,653.76
perf,"resnet_50:res3a_branch2b",mb50ic128ih28oc128oh28kh3ph1n"resnet_50:res3a_branch2b",11.0166,0,12.6211,872.872,12.7829,861.824
perf,"resnet_50:res3a_branch2c",mb50ic128ih28oc512oh28kh1n"resnet_50:res3a_branch2c",5.13802,0,4.07178,1261.86,4.15165,1237.59
perf,"resnet_50:res3b_branch2a",mb50ic512ih28oc128oh28kh1n"resnet_50:res3b_branch2a",5.13802,0,3.51367,1462.29,3.59971,1427.34
perf,"resnet_50:res4a_branch1",mb50ic512ih28oc1024oh14kh1sh2n"resnet_50:res4a_branch1",10.276,0,7.84497,1309.89,7.98285,1287.27
perf,"resnet_50:res4a_branch2a",mb50ic512ih28oc256oh14kh1sh2n"resnet_50:res4a_branch2a",2.56901,0,2.62744,977.762,2.68325,957.425
perf,"resnet_50:res4a_branch2b",mb50ic256ih14oc256oh14kh3ph1n"resnet_50:res4a_branch2b",10.4858,0,9.92236,1056.78,10.0032,1048.24
perf,"resnet_50:res4a_branch2c",mb50ic256ih14oc1024oh14kh1n"resnet_50:res4a_branch2c",5.13802,0,3.65381,1406.21,3.72132,1380.7
perf,"resnet_50:res4b_branch2a",mb50ic1024ih14oc256oh14kh1n"resnet_50:res4b_branch2a",5.13802,0,3.36572,1526.57,3.45585,1486.76
perf,"resnet_50:res5a_branch1",mb50ic1024ih14oc2048oh7kh1sh2n"resnet_50:res5a_branch1",10.276,0,8.74927,1174.5,8.8413,1162.28
perf,"resnet_50:res5a_branch2a",mb50ic1024ih14oc512oh7kh1sh2n"resnet_50:res5a_branch2a",2.56901,0,2.47852,1036.51,2.58451,994.003
perf,"resnet_50:res5a_branch2b",mb50ic512ih7oc512oh7kh3ph1n"resnet_50:res5a_branch2b",9.4634,0,9.91333,954.613,10.1163,935.46
perf,"resnet_50:res5a_branch2c",mb50ic512ih7oc2048oh7kh1n"resnet_50:res5a_branch2c",5.13802,0,4.07422,1261.11,4.12571,1245.37
perf,"resnet_50:res5b_branch2a",mb50ic2048ih7oc512oh7kh1n"resnet_50:res5b_branch2a",5.13802,0,4.01953,1278.26,4.10072,1252.96
perf,"googlenet_v1:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v1:conv1/7x7_s2",22.3132,0,33.0017,676.122,33.7188,661.743
perf,"googlenet_v1:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v1:conv2/3x3_reduce",2.46625,0,2.56055,963.173,2.68475,918.614
perf,"googlenet_v1:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v1:conv2/3x3",65.0128,0,45.7319,1421.61,47.0552,1381.63
perf,"googlenet_v1:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v1:inception_3a/1x1",1.84969,0,0.936768,1974.54,1.00637,1837.98
perf,"googlenet_v1:inception_3a/3x3_reduce",mb96ic192ih28oc96oh28kh1n"googlenet_v1:inception_3a/3x3_reduce",2.77453,0,1.62573,1706.64,1.71109,1621.5
perf,"googlenet_v1:inception_3a/3x3",mb96ic96ih28oc128oh28kh3ph1n"googlenet_v1:inception_3a/3x3",15.8639,0,13.8364,1146.53,14.02,1131.52
perf,"googlenet_v1:inception_3a/5x5_reduce",mb96ic192ih28oc16oh28kh1n"googlenet_v1:inception_3a/5x5_reduce",0.462422,0,0.408936,1130.79,0.457437,1010.9
perf,"googlenet_v1:inception_3a/5x5",mb96ic16ih28oc32oh28kh5ph2n"googlenet_v1:inception_3a/5x5",1.76515,0,3.07202,574.588,3.28365,537.556
perf,"googlenet_v1:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v1:inception_3a/pool_proj",0.924844,0,0.586426,1577.09,0.6384,1448.69
perf,"googlenet_v1:inception_3b/1x1",mb96ic256ih28oc128oh28kh1n"googlenet_v1:inception_3b/1x1",4.9325,0,2.79785,1762.96,3.0331,1626.22
perf,"googlenet_v1:inception_3b/3x3",mb96ic128ih28oc192oh28kh3ph1n"googlenet_v1:inception_3b/3x3",31.7278,0,22.4204,1415.13,23.0563,1376.1
perf,"googlenet_v1:inception_3b/5x5_reduce",mb96ic256ih28oc32oh28kh1n"googlenet_v1:inception_3b/5x5_reduce",1.23313,0,0.791504,1557.95,0.843935,1461.16
perf,"googlenet_v1:inception_3b/5x5",mb96ic32ih28oc96oh28kh5ph2n"googlenet_v1:inception_3b/5x5",10.5909,0,10.3621,1022.08,10.659,993.613
perf,"googlenet_v1:inception_3b/pool_proj",mb96ic256ih28oc64oh28kh1n"googlenet_v1:inception_3b/pool_proj",2.46625,0,1.17578,2097.54,1.26659,1947.15
perf,"googlenet_v1:inception_4a/1x1",mb96ic480ih14oc192oh14kh1n"googlenet_v1:inception_4a/1x1",3.46817,0,1.48462,2336.06,1.56996,2209.08
perf,"googlenet_v1:inception_4a/3x3_reduce",mb96ic480ih14oc96oh14kh1n"googlenet_v1:inception_4a/3x3_reduce",1.73408,0,0.75708,2290.49,0.810761,2138.83
perf,"googlenet_v1:inception_4a/3x3",mb96ic96ih14oc208oh14kh3ph1n"googlenet_v1:inception_4a/3x3",6.13417,0,3.83228,1600.66,4.08344,1502.2
perf,"googlenet_v1:inception_4a/5x5_reduce",mb96ic480ih14oc16oh14kh1n"googlenet_v1:inception_4a/5x5_reduce",0.289014,0,0.181885,1588.99,0.200758,1439.61
perf,"googlenet_v1:inception_4a/5x5",mb96ic16ih14oc48oh14kh5ph2n"googlenet_v1:inception_4a/5x5",0.60398,0,0.808838,746.725,0.92505,652.915
perf,"googlenet_v1:inception_4a/pool_proj",mb96ic480ih14oc64oh14kh1n"googlenet_v1:inception_4a/pool_proj",1.15606,0,0.530029,2181.12,0.566318,2041.35
perf,"googlenet_v1:loss1/conv",mb96ic512ih4oc128oh4kh1n"googlenet_v1:loss1/conv",0.201327,0,0.125488,1604.35,0.139975,1438.3
perf,"googlenet_v1:inception_4b/1x1",mb96ic512ih14oc160oh14kh1n"googlenet_v1:inception_4b/1x1",3.08281,0,1.33618,2307.18,1.41686,2175.81
perf,"googlenet_v1:inception_4b/3x3_reduce",mb96ic512ih14oc112oh14kh1n"googlenet_v1:inception_4b/3x3_reduce",2.15797,0,0.943604,2286.95,1.00436,2148.59
perf,"googlenet_v1:inception_4b/3x3",mb96ic112ih14oc224oh14kh3ph1n"googlenet_v1:inception_4b/3x3",7.70703,0,4.76953,1615.89,5.03814,1529.74
perf,"googlenet_v1:inception_4b/5x5_reduce",mb96ic512ih14oc24oh14kh1n"googlenet_v1:inception_4b/5x5_reduce",0.462422,0,0.253662,1822.98,0.27586,1676.29
perf,"googlenet_v1:inception_4b/5x5",mb96ic24ih14oc64oh14kh5ph2n"googlenet_v1:inception_4b/5x5",1.20796,0,1.33252,906.523,1.49184,809.709
perf,"googlenet_v1:inception_4b/pool_proj",mb96ic512ih14oc64oh14kh1n"googlenet_v1:inception_4b/pool_proj",1.23313,0,0.562012,2194.13,0.60574,2035.73
perf,"googlenet_v1:inception_4c/1x1",mb96ic512ih14oc128oh14kh1n"googlenet_v1:inception_4c/1x1",2.46625,0,1.07349,2297.42,1.1331,2176.54
perf,"googlenet_v1:inception_4c/3x3",mb96ic128ih14oc256oh14kh3ph1n"googlenet_v1:inception_4c/3x3",10.0663,0,5.95703,1689.82,6.25641,1608.96
perf,"googlenet_v1:inception_4d/3x3_reduce",mb96ic512ih14oc144oh14kh1n"googlenet_v1:inception_4d/3x3_reduce",2.77453,0,1.19531,2321.18,1.25718,2206.94
perf,"googlenet_v1:inception_4d/3x3",mb96ic144ih14oc288oh14kh3ph1n"googlenet_v1:inception_4d/3x3",12.7402,0,7.37939,1726.46,7.74971,1643.96
perf,"googlenet_v1:inception_4d/5x5_reduce",mb96ic512ih14oc32oh14kh1n"googlenet_v1:inception_4d/5x5_reduce",0.616563,0,0.314209,1962.27,0.338102,1823.6
perf,"googlenet_v1:inception_4d/5x5",mb96ic32ih14oc64oh14kh5ph2n"googlenet_v1:inception_4d/5x5",1.61061,0,1.77515,907.313,1.92699,835.818
perf,"googlenet_v1:loss2/conv",mb96ic528ih4oc128oh4kh1n"googlenet_v1:loss2/conv",0.207618,0,0.128662,1613.67,0.161412,1286.26
perf,"googlenet_v1:inception_4e/1x1",mb96ic528ih14oc256oh14kh1n"googlenet_v1:inception_4e/1x1",5.08664,0,2.1814,2331.83,2.28063,2230.36
perf,"googlenet_v1:inception_4e/3x3_reduce",mb96ic528ih14oc160oh14kh1n"googlenet_v1:inception_4e/3x3_reduce",3.17915,0,1.37427,2313.34,1.4518,2189.79
perf,"googlenet_v1:inception_4e/3x3",mb96ic160ih14oc320oh14kh3ph1n"googlenet_v1:inception_4e/3x3",15.7286,0,8.94458,1758.45,9.33671,1684.6
perf,"googlenet_v1:inception_4e/5x5_reduce",mb96ic528ih14oc32oh14kh1n"googlenet_v1:inception_4e/5x5_reduce",0.63583,0,0.322998,1968.53,0.350541,1813.85
perf,"googlenet_v1:inception_4e/5x5",mb96ic32ih14oc128oh14kh5ph2n"googlenet_v1:inception_4e/5x5",3.22123,0,2.51758,1279.49,2.70254,1191.92
perf,"googlenet_v1:inception_4e/pool_proj",mb96ic528ih14oc128oh14kh1n"googlenet_v1:inception_4e/pool_proj",2.54332,0,1.10107,2309.85,1.16696,2179.43
perf,"googlenet_v1:inception_5a/1x1",mb96ic832ih7oc256oh7kh1n"googlenet_v1:inception_5a/1x1",2.00383,0,1.01611,1972.05,1.06389,1883.5
perf,"googlenet_v1:inception_5a/3x3_reduce",mb96ic832ih7oc160oh7kh1n"googlenet_v1:inception_5a/3x3_reduce",1.25239,0,0.638184,1962.43,0.674344,1857.2
perf,"googlenet_v1:inception_5a/3x3",mb96ic160ih7oc320oh7kh3ph1n"googlenet_v1:inception_5a/3x3",3.54877,0,2.59668,1366.66,2.69983,1314.44
perf,"googlenet_v1:inception_5a/5x5_reduce",mb96ic832ih7oc32oh7kh1n"googlenet_v1:inception_5a/5x5_reduce",0.250479,0,0.15918,1573.56,0.175808,1424.73
perf,"googlenet_v1:inception_5a/5x5",mb96ic32ih7oc128oh7kh5ph2n"googlenet_v1:inception_5a/5x5",0.661389,0,0.744873,887.922,0.787685,839.662
perf,"googlenet_v1:inception_5a/pool_proj",mb96ic832ih7oc128oh7kh1n"googlenet_v1:inception_5a/pool_proj",1.00191,0,0.52417,1911.43,0.55806,1795.35
perf,"googlenet_v1:inception_5b/1x1",mb96ic832ih7oc384oh7kh1n"googlenet_v1:inception_5b/1x1",3.00574,0,1.50635,1995.38,1.58922,1891.33
perf,"googlenet_v1:inception_5b/3x3_reduce",mb96ic832ih7oc192oh7kh1n"googlenet_v1:inception_5b/3x3_reduce",1.50287,0,0.767822,1957.32,0.810336,1854.63
perf,"googlenet_v1:inception_5b/3x3",mb96ic192ih7oc384oh7kh3ph1n"googlenet_v1:inception_5b/3x3",5.11024,0,3.58789,1424.3,3.7314,1369.52
perf,"googlenet_v1:inception_5b/5x5_reduce",mb96ic832ih7oc48oh7kh1n"googlenet_v1:inception_5b/5x5_reduce",0.375718,0,0.21875,1717.57,0.238082,1578.1
perf,"googlenet_v1:inception_5b/5x5",mb96ic48ih7oc128oh7kh5ph2n"googlenet_v1:inception_5b/5x5",0.992084,0,1.09326,907.453,1.14304,867.931
perf,"googlenet_v2:conv1/7x7_s2",mb96ic3ih224oc64oh112kh7sh2ph3n"googlenet_v2:conv1/7x7_s2",22.3132,0,30.7483,725.673,33.211,671.862
perf,"googlenet_v2:conv2/3x3_reduce",mb96ic64ih56oc64oh56kh1n"googlenet_v2:conv2/3x3_reduce",2.46625,0,2.58667,953.446,2.70942,910.251
perf,"googlenet_v2:conv2/3x3",mb96ic64ih56oc192oh56kh3ph1n"googlenet_v2:conv2/3x3",65.0128,0,49.2004,1321.39,50.0057,1300.11
perf,"googlenet_v2:inception_3a/1x1",mb96ic192ih28oc64oh28kh1n"googlenet_v2:inception_3a/1x1",1.84969,0,0.914551,2022.51,0.9749,1897.31
perf,"googlenet_v2:inception_3a/3x3",mb96ic64ih28oc64oh28kh3ph1n"googlenet_v2:inception_3a/3x3",5.28797,0,5.71582,925.146,5.88318,898.829
perf,"googlenet_v2:inception_3a/double3x3a",mb96ic64ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3a",7.93195,0,7.3938,1072.78,7.63936,1038.3
perf,"googlenet_v2:inception_3a/double3x3b",mb96ic96ih28oc96oh28kh3ph1n"googlenet_v2:inception_3a/double3x3b",11.8979,0,11.5117,1033.55,12.058,986.723
perf,"googlenet_v2:inception_3a/pool_proj",mb96ic192ih28oc32oh28kh1n"googlenet_v2:inception_3a/pool_proj",0.924844,0,0.583984,1583.68,0.634854,1456.78
perf,"googlenet_v2:inception_3b/1x1",mb96ic256ih28oc64oh28kh1n"googlenet_v2:inception_3b/1x1",2.46625,0,1.21387,2031.73,1.29123,1910
perf,"googlenet_v2:inception_3c/3x3_reduce",mb96ic320ih28oc128oh28kh1n"googlenet_v2:inception_3c/3x3_reduce",6.16563,0,3.60083,1712.28,3.68333,1673.93
perf,"googlenet_v2:inception_3c/3x3",mb96ic128ih28oc160oh14kh3sh2ph1n"googlenet_v2:inception_3c/3x3",6.60996,0,4.42969,1492.2,4.68307,1411.46
perf,"googlenet_v2:inception_3c/double3x3_reduce",mb96ic320ih28oc64oh28kh1n"googlenet_v2:inception_3c/double3x3_reduce",3.08281,0,1.51733,2031.73,1.58682,1942.77
perf,"googlenet_v2:inception_3c/double3x3b",mb96ic96ih28oc96oh14kh3sh2ph1n"googlenet_v2:inception_3c/double3x3b",2.97448,0,2.47607,1201.29,2.63818,1127.48
perf,"googlenet_v2:loss1/conv",mb96ic576ih4oc128oh4kh1n"googlenet_v2:loss1/conv",0.226492,0,0.137695,1644.88,0.15161,1493.92
perf,"googlenet_v2:inception_4a/1x1",mb96ic576ih14oc224oh14kh1n"googlenet_v2:inception_4a/1x1",4.85543,0,2.09497,2317.66,2.18926,2217.84
perf,"googlenet_v2:inception_4a/3x3_reduce",mb96ic576ih14oc64oh14kh1n"googlenet_v2:inception_4a/3x3_reduce",1.38727,0,0.631348,2197.31,0.680833,2037.6
perf,"googlenet_v2:inception_4a/3x3",mb96ic64ih14oc96oh14kh3ph1n"googlenet_v2:inception_4a/3x3",1.88744,0,1.62256,1163.25,1.74793,1079.81
perf,"googlenet_v2:inception_4a/double3x3_reduce",mb96ic576ih14oc96oh14kh1n"googlenet_v2:inception_4a/double3x3_reduce",2.0809,0,0.916016,2271.69,0.976079,2131.9
perf,"googlenet_v2:inception_4a/double3x3a",mb96ic96ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3a",3.77487,0,2.77808,1358.81,2.97452,1269.07
perf,"googlenet_v2:inception_4a/double3x3b",mb96ic128ih14oc128oh14kh3ph1n"googlenet_v2:inception_4a/double3x3b",5.03316,0,3.70068,1360.06,3.92975,1280.78
perf,"googlenet_v2:inception_4a/pool_proj",mb96ic576ih14oc128oh14kh1n"googlenet_v2:inception_4a/pool_proj",2.77453,0,1.20923,2294.46,1.26857,2187.13
perf,"googlenet_v2:inception_4b/1x1",mb96ic576ih14oc192oh14kh1n"googlenet_v2:inception_4b/1x1",4.1618,0,1.78711,2328.79,1.86861,2227.21
perf,"googlenet_v2:inception_4c/1x1",mb96ic576ih14oc160oh14kh1n"googlenet_v2:inception_4c/1x1",3.46817,0,1.50049,2311.36,1.59106,2179.79
perf,"googlenet_v2:inception_4c/3x3",mb96ic128ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/3x3",6.29146,0,4.34277,1448.72,4.59377,1369.56
perf,"googlenet_v2:inception_4c/double3x3b",mb96ic160ih14oc160oh14kh3ph1n"googlenet_v2:inception_4c/double3x3b",7.86432,0,5.48804,1432.99,5.78856,1358.6
perf,"googlenet_v2:inception_4d/3x3",mb96ic128ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/3x3",7.54975,0,4.81274,1568.7,5.11668,1475.52
perf,"googlenet_v2:inception_4d/double3x3a",mb96ic160ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3a",9.43718,0,6.11157,1544.15,6.38633,1477.72
perf,"googlenet_v2:inception_4d/double3x3b",mb96ic192ih14oc192oh14kh3ph1n"googlenet_v2:inception_4d/double3x3b",11.3246,0,7.51514,1506.91,7.79665,1452.5
perf,"googlenet_v2:inception_4e/3x3",mb96ic128ih14oc192oh7kh3sh2ph1n"googlenet_v2:inception_4e/3x3",1.88744,0,1.4541,1298.01,1.53175,1232.21
perf,"googlenet_v2:inception_4e/double3x3a",mb96ic192ih14oc256oh14kh3ph1n"googlenet_v2:inception_4e/double3x3a",15.0995,0,9.25269,1631.9,9.53683,1583.28
perf,"googlenet_v2:inception_4e/double3x3b",mb96ic256ih14oc256oh7kh3sh2ph1n"googlenet_v2:inception_4e/double3x3b",5.03316,0,3.47583,1448.05,3.65234,1378.06
perf,"googlenet_v2:loss2/conv",mb96ic1024ih2oc128oh2kh1n"googlenet_v2:loss2/conv",0.100663,0,0.222412,452.598,0.277447,362.82
perf,"googlenet_v2:inception_5a/1x1",mb96ic1024ih7oc352oh7kh1n"googlenet_v2:inception_5a/1x1",3.39109,0,1.73315,1956.6,1.84746,1835.55
perf,"googlenet_v2:inception_5a/3x3_reduce",mb96ic1024ih7oc192oh7kh1n"googlenet_v2:inception_5a/3x3_reduce",1.84969,0,0.9646,1917.57,1.02796,1799.38
perf,"googlenet_v2:inception_5a/3x3",mb96ic192ih7oc320oh7kh3ph1n"googlenet_v2:inception_5a/3x3",4.25853,0,3.09155,1377.47,3.21496,1324.6
perf,"googlenet_v2:inception_5a/double3x3_reduce",mb96ic1024ih7oc160oh7kh1n"googlenet_v2:inception_5a/double3x3_reduce",1.54141,0,0.79541,1937.88,0.866346,1779.2
perf,"googlenet_v2:inception_5a/double3x3a",mb96ic160ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3a",2.48414,0,1.95166,1272.84,2.03095,1223.15
perf,"googlenet_v2:inception_5a/double3x3b",mb96ic224ih7oc224oh7kh3ph1n"googlenet_v2:inception_5a/double3x3b",3.4778,0,2.70239,1286.93,2.81374,1236.01
perf,"googlenet_v2:inception_5a/pool_proj",mb96ic1024ih7oc128oh7kh1n"googlenet_v2:inception_5a/pool_proj",1.23313,0,0.653809,1886.06,0.705356,1748.23
perf,"googlenet_v2:inception_5b/double3x3a",mb96ic192ih7oc224oh7kh3ph1n"googlenet_v2:inception_5b/double3x3a",2.98097,0,2.32153,1284.05,2.41544,1234.13
perf,"googlenet_v3:conv_conv2d",mb22ic3ih299oc32oh149kh3sh2n"googlenet_v3:conv_conv2d",0.843993,0,6.92041,121.957,7.31249,115.418
perf,"googlenet_v3:conv_1_1_conv2d",mb22ic32ih149oc32oh147kh3n"googlenet_v3:conv_1_1_conv2d",8.76254,0,39.3118,222.899,45.1652,194.011
perf,"googlenet_v3:conv_2_2_conv2d",mb22ic32ih147oc64oh147kh3ph1n"googlenet_v3:conv_2_2_conv2d",17.3665,0,40.1902,432.107,41.8151,415.316
perf,"googlenet_v3:conv_3_3_conv2d",mb22ic64ih73oc80oh73kh1n"googlenet_v3:conv_3_3_conv2d",1.20052,0,1.15723,1037.41,1.22686,978.528
perf,"googlenet_v3:conv_4_4_conv2d",mb22ic80ih73oc192oh71kh3n"googlenet_v3:conv_4_4_conv2d",30.6622,0,39.6914,772.514,45.5416,673.278
perf,"googlenet_v3:mixed_conv_conv2d",mb22ic192ih35oc64oh35kh1n"googlenet_v3:mixed_conv_conv2d",0.662323,0,0.627441,1055.59,0.655598,1010.26
perf,"googlenet_v3:mixed_tower_conv_conv2d",mb22ic192ih35oc48oh35kh1n"googlenet_v3:mixed_tower_conv_conv2d",0.496742,0,0.499756,993.97,0.520844,953.726
perf,"googlenet_v3:mixed_tower_conv_1_conv2d",mb22ic48ih35oc64oh35kh5ph2n"googlenet_v3:mixed_tower_conv_1_conv2d",3.86053,0,10.9121,353.784,11.1098,347.489
perf,"googlenet_v3:mixed_tower_1_conv_1_conv2d",mb22ic64ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_1_conv2d",2.86799,0,6.12769,468.039,6.46523,443.603
perf,"googlenet_v3:mixed_tower_1_conv_2_conv2d",mb22ic96ih35oc96oh35kh3ph1n"googlenet_v3:mixed_tower_1_conv_2_conv2d",4.30199,0,9.26709,464.223,9.53251,451.297
perf,"googlenet_v3:mixed_tower_2_conv_conv2d",mb22ic192ih35oc32oh35kh1n"googlenet_v3:mixed_tower_2_conv_conv2d",0.331162,0,0.371338,891.807,0.389563,850.085
perf,"googlenet_v3:mixed_1_conv_conv2d",mb22ic256ih35oc64oh35kh1n"googlenet_v3:mixed_1_conv_conv2d",0.883098,0,0.782227,1128.95,0.816197,1081.97
perf,"googlenet_v3:mixed_1_tower_conv_conv2d",mb22ic256ih35oc48oh35kh1n"googlenet_v3:mixed_1_tower_conv_conv2d",0.662323,0,0.624512,1060.55,0.648523,1021.28
perf,"googlenet_v3:mixed_2_conv_conv2d",mb22ic288ih35oc64oh35kh1n"googlenet_v3:mixed_2_conv_conv2d",0.993485,0,0.86084,1154.09,0.896218,1108.53
perf,"googlenet_v3:mixed_2_tower_conv_conv2d",mb22ic288ih35oc48oh35kh1n"googlenet_v3:mixed_2_tower_conv_conv2d",0.745114,0,0.695801,1070.87,0.726696,1025.34
perf,"googlenet_v3:mixed_3_conv_conv2d",mb22ic288ih35oc384oh17kh3sh2n"googlenet_v3:mixed_3_conv_conv2d",12.6566,0,13.8274,915.327,14.0831,898.709
perf,"googlenet_v3:mixed_3_tower_conv_2_conv2d",mb22ic96ih35oc96oh17kh3sh2n"googlenet_v3:mixed_3_tower_conv_2_conv2d",1.05472,0,1.72119,612.782,1.90446,553.813
perf,"googlenet_v3:mixed_4_conv_conv2d",mb22ic768ih17oc192oh17kh1n"googlenet_v3:mixed_4_conv_conv2d",1.87505,0,1.53516,1221.41,1.57851,1187.86
perf,"googlenet_v3:mixed_4_tower_conv_conv2d",mb22ic768ih17oc128oh17kh1n"googlenet_v3:mixed_4_tower_conv_conv2d",1.25003,0,1.03613,1206.44,1.07024,1167.99
perf,"googlenet_v3:mixed_4_tower_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_conv_1_conv2d",1.31131,0,2.0166,650.257,2.17097,604.021
perf,"googlenet_v3:mixed_4_tower_conv_2_conv2d",mb22ic128ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_conv_2_conv2d",1.96696,0,2.64282,744.267,2.78049,707.417
perf,"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",mb22ic128ih17iw17oc128oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_4_tower_1_conv_1_conv2d",1.31131,0,2.05176,639.115,2.22267,589.97
perf,"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",mb22ic128ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_4_tower_1_conv_4_conv2d",1.96696,0,2.59448,758.134,2.74762,715.878
perf,"googlenet_v3:mixed_5_tower_conv_conv2d",mb22ic768ih17oc160oh17kh1n"googlenet_v3:mixed_5_tower_conv_conv2d",1.56254,0,1.27319,1227.26,1.30217,1199.95
perf,"googlenet_v3:mixed_5_tower_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_conv_1_conv2d",2.04892,0,2.8855,710.076,3.03795,674.442
perf,"googlenet_v3:mixed_5_tower_conv_2_conv2d",mb22ic160ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_conv_2_conv2d",2.45871,0,3.28467,748.54,3.45949,710.714
perf,"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",mb22ic160ih17iw17oc160oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_5_tower_1_conv_1_conv2d",2.04892,0,2.93945,697.042,3.07401,666.531
perf,"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",mb22ic160ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_5_tower_1_conv_4_conv2d",2.45871,0,3.24194,758.405,3.39857,723.453
perf,"googlenet_v3:mixed_7_tower_conv_1_conv2d",mb22ic192ih17iw17oc192oh17ow17kh1kw7ph0pw3n"googlenet_v3:mixed_7_tower_conv_1_conv2d",2.95045,0,4.08398,722.443,4.22178,698.864
perf,"googlenet_v3:mixed_7_tower_conv_2_conv2d",mb22ic192ih17iw17oc192oh17ow17kh7kw1ph3pw0n"googlenet_v3:mixed_7_tower_conv_2_conv2d",2.95045,0,4.09058,721.279,4.22078,699.029
perf,"googlenet_v3:mixed_8_tower_conv_1_conv2d",mb22ic192ih17oc320oh8kh3sh2n"googlenet_v3:mixed_8_tower_conv_1_conv2d",1.55714,0,1.61353,965.052,1.71349,908.752
perf,"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",mb22ic192ih17oc192oh8kh3sh2n"googlenet_v3:mixed_8_tower_1_conv_3_conv2d",0.934281,0,1.15283,810.423,1.25034,747.224
perf,"googlenet_v3:mixed_9_conv_conv2d",mb22ic1280ih8oc320oh8kh1n"googlenet_v3:mixed_9_conv_conv2d",1.15343,0,0.891602,1293.66,0.929042,1241.53
perf,"googlenet_v3:mixed_9_tower_conv_conv2d",mb22ic1280ih8oc384oh8kh1n"googlenet_v3:mixed_9_tower_conv_conv2d",1.38412,0,1.05981,1306,1.10608,1251.38
perf,"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",mb22ic384ih8iw8oc384oh8ow8kh1kw3ph0pw1n"googlenet_v3:mixed_9_tower_mixed_conv_conv2d",1.1419,0,1.25854,907.317,1.31156,870.64
perf,"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",mb22ic384ih8iw8oc384oh8ow8kh3kw1ph1pw0n"googlenet_v3:mixed_9_tower_mixed_conv_1_conv2d",1.1419,0,1.28223,890.56,1.34459,849.255
perf,"googlenet_v3:mixed_9_tower_1_conv_conv2d",mb22ic1280ih8oc448oh8kh1n"googlenet_v3:mixed_9_tower_1_conv_conv2d",1.61481,0,1.23584,1306.65,1.28444,1257.21
perf,"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",mb22ic448ih8oc384oh8kh3ph1n"googlenet_v3:mixed_9_tower_1_conv_1_conv2d",3.66359,0,4.10669,892.104,4.3009,851.819
perf,"googlenet_v3:mixed_9_tower_2_conv_conv2d",mb22ic1280ih8oc192oh8kh1n"googlenet_v3:mixed_9_tower_2_conv_conv2d",0.69206,0,0.546143,1267.18,0.572574,1208.68
perf,"googlenet_v3:mixed_10_conv_conv2d",mb22ic2048ih8oc320oh8kh1n"googlenet_v3:mixed_10_conv_conv2d",1.84549,0,1.4585,1265.34,1.53385,1203.18
perf,"googlenet_v3:mixed_10_tower_conv_conv2d",mb22ic2048ih8oc384oh8kh1n"googlenet_v3:mixed_10_tower_conv_conv2d",2.21459,0,1.74438,1269.56,1.83215,1208.74
perf,"googlenet_v3:mixed_10_tower_1_conv_conv2d",mb22ic2048ih8oc448oh8kh1n"googlenet_v3:mixed_10_tower_1_conv_conv2d",2.58369,0,2.03735,1268.16,2.15424,1199.35
perf,"googlenet_v3:mixed_10_tower_2_conv_conv2d",mb22ic2048ih8oc192oh8kh1n"googlenet_v3:mixed_10_tower_2_conv_conv2d",1.1073,0,0.883789,1252.9,0.943398,1173.73
tests:169 passed:0 skipped:0 mistrusted:0 unimplemented:0 failed:0
total perf: min(ms):4374.2 avg(ms):4798.94
```

