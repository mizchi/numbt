name = "mizchi/numbt"

version = "0.2.5"

import {
  "mizchi/blas@0.1.3",
}

readme = "README.md"

repository = "https://github.com/mizchi/numbt"

license = "Apache-2.0"

keywords = [ "numpy", "numerical", "blas", "matrix" ]

description = "NumPy-style numerical computing library for MoonBit"

source = "src"

preferred_target = "native"

supported_targets = "native"

options(
  "--moonbit-unstable-prebuild": "scripts/native-link.mbtx",
)
