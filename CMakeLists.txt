# SPDX-License-Identifier: GPL-3.0-or-later

cmake_minimum_required(VERSION 3.22)
project(idroid LANGUAGES CXX ASM)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(APPLE)
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti
                      -fno-stack-protector)
  set(IDROID_PLATFORM_SRCS kernel/entry_macos.S kernel/os_compat_macos.cpp)
else()
  # Android arm64: configure with the NDK toolchain (scripts/build.sh).
  add_compile_options(-Wall -Wextra -Wno-unused-parameter -fno-exceptions -fno-rtti
                      -fno-stack-protector -U_FORTIFY_SOURCE -D_FORTIFY_SOURCE=0)
  set(IDROID_PLATFORM_SRCS kernel/entry.S)
endif()

add_executable(ikernel
  kernel/main.cpp
  kernel/log.cpp
  kernel/darwin.cpp
  kernel/cred.cpp
  kernel/vm.cpp
  kernel/loader.cpp
  kernel/commpage.cpp
  kernel/counter.cpp
  kernel/path.cpp
  kernel/identity.cpp
  kernel/signals.cpp
  kernel/isa_compat.cpp
  ${IDROID_PLATFORM_SRCS}
  kernel/trap.cpp
  kernel/bsd.cpp
  kernel/bsd_aio.cpp
  kernel/bsd_lock.cpp
  kernel/bsd_fd.cpp
  kernel/bsd_sysctl.cpp
  kernel/bsd_proc.cpp
  kernel/bsd_fs.cpp
  kernel/bsd_net.cpp
  kernel/bsd_if.cpp
  kernel/bsd_misc.cpp
  kernel/fileport.cpp
  kernel/codesign.cpp
  kernel/mach.cpp
  kernel/mig.cpp
  kernel/ipc.cpp
  kernel/iosurface.cpp
  kernel/gpu.cpp
  kernel/shm.cpp
  kernel/sem.cpp
  kernel/proc.cpp
  kernel/memobj.cpp
  kernel/iokit.cpp
  kernel/battery.cpp
  kernel/sensors.cpp
  kernel/torch.cpp
  kernel/wifi.cpp
  kernel/hostlink.cpp
  kernel/threads.cpp
  kernel/kevent.cpp
)
target_include_directories(ikernel PRIVATE kernel)
if(NOT APPLE)
  target_link_options(ikernel PRIVATE -static)
endif()
