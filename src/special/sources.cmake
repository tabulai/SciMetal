list(APPEND SM_FAMILY_SOURCES src/special/voigt.cpp src/special/voigt_line.cpp src/special/map_ternary.cpp)
set_property(SOURCE src/special/voigt_line.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-fast-math -ffp-contract=off)
list(APPEND SM_METAL_SOURCES src/special/voigt.metal)
