cmake_minimum_required(VERSION 3.16)
project(AudioCompAnalyzer CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(MSVC)
    add_compile_options(/W3 /O2 /arch:AVX2)
else()
    add_compile_options(-O2 -Wall -msse4.2)
endif()

add_executable(audiocomp main.cpp)

target_link_libraries(audiocomp PRIVATE ole32)

if(WIN32)
    # WASAPI is part of the Windows SDK; ks.h / ksmedia.h come with it
    target_compile_definitions(audiocomp PRIVATE _WIN32_WINNT=0x0A00)
endif()
