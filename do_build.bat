@echo off
setlocal
set SRC=C:\source\matrixFreePD
set OUT=%SRC%\build_direct
call "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
if not exist "%OUT%" mkdir "%OUT%"
cd /d "%OUT%"
set NVCC="C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.3\bin\nvcc.exe"
set FLAGS=-O3 --use_fast_math -std=c++17 -arch=sm_86 -I%SRC%\src -Xcompiler "/std:c++17 /EHsc /O2 /utf-8"
set CUDART=-lcudart -lcublas

echo === compiling pamf.cu (maxrregcount=64) ===
%NVCC% %FLAGS% -maxrregcount=64 -c %SRC%\src\pamf.cu -o pamf.obj || (echo FAIL pamf & exit /b 1)
for %%F in (main mesh pairs tfa famf cg bc rhs) do (
  echo === compiling %%F.cu ===
  %NVCC% %FLAGS% -c %SRC%\src\%%F.cu -o %%F.obj || (echo FAIL %%F & exit /b 1)
)
echo === linking ===
%NVCC% -arch=sm_86 pamf.obj main.obj mesh.obj pairs.obj tfa.obj famf.obj cg.obj bc.obj rhs.obj -o mfpd.exe %CUDART% || (echo LINK FAIL & exit /b 1)
echo BUILD_EXIT=0
endlocal
