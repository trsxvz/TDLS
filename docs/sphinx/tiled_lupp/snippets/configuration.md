# Configuration

The knobs of `TiledLUppConfig`, one snippet each, on CPU. Their roles
are listed on the {doc}`family page <../index>`.

## Defaults

The default configuration, and the two solvers instantiated with it:
it is also the default of their configuration argument. Tiles of 4
make this 4 x 4 matrix a single tile.

$$
A = \left(\begin{array}{cccc}
4 & 1 & 0 & 2 \\
1 & 5 & 1 & 0 \\
0 & 1 & 6 & 1 \\
2 & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_defaults.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Tile size

The same 6 x 6 matrix under two tile sizes: one full tile of 4 with a
trailing tile of 2, or a 2 x 2 grid of full tiles of 3.

$$
\left(\begin{array}{cccc|cc}
8 & 1 & 0 & 0 & 2 & 0 \\
1 & 8 & 1 & 0 & 0 & 2 \\
0 & 1 & 8 & 1 & 0 & 0 \\
0 & 0 & 1 & 8 & 1 & 0 \\ \hline
2 & 0 & 0 & 1 & 8 & 1 \\
0 & 2 & 0 & 0 & 1 & 8
\end{array}\right)
\qquad
\left(\begin{array}{ccc|ccc}
8 & 1 & 0 & 0 & 2 & 0 \\
1 & 8 & 1 & 0 & 0 & 2 \\
0 & 1 & 8 & 1 & 0 & 0 \\ \hline
0 & 0 & 1 & 8 & 1 & 0 \\
2 & 0 & 0 & 1 & 8 & 1 \\
0 & 2 & 0 & 0 & 1 & 8
\end{array}\right)
$$

$$
b = \begin{pmatrix} 20 \\ 32 \\ 30 \\ 40 \\ 52 \\ 57 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \\ 5 \\ 6 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_tile_size.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## A single tile

A tile size equal to the dimension: the whole matrix is one tile.

$$
A = \begin{pmatrix}
4 & 1 & 0 & 2 \\
1 & 5 & 1 & 0 \\
0 & 1 & 6 & 1 \\
2 & 0 & 1 & 7
\end{pmatrix}, \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_single_tile.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## A tile larger than the dimension

A tile size above the dimension: the grid is a single partial tile.

$$
A = \begin{pmatrix}
3 & 1 & 0 \\
1 & 4 & 1 \\
0 & 1 & 5
\end{pmatrix}, \quad
b = \begin{pmatrix} 5 \\ 12 \\ 17 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_tile_larger.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Scalar tiles

Tiles of one element: every step handles one pivot.

$$
A = \left(\begin{array}{c|c|c|c}
4 & 1 & 0 & 2 \\ \hline
1 & 5 & 1 & 0 \\ \hline
0 & 1 & 6 & 1 \\ \hline
2 & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_scalar_tiles.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Schedules

The two elimination schedules on the same system.

$$
A = \left(\begin{array}{cc|cc}
4 & 1 & 0 & 2 \\
1 & 5 & 1 & 0 \\ \hline
0 & 1 & 6 & 1 \\
2 & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_schedules.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Pivot thresholds

The last pivot is tiny. The default floor accepts it, a raised one
declares the matrix singular. The floor may not exceed
`oot_pivot_threshold`, which is raised with it.

$$
A = \left(\begin{array}{cc|cc}
4 & 1 & 0 & 0 \\
1 & 5 & 0 & 0 \\ \hline
0 & 0 & 6 & 0 \\
0 & 0 & 0 & \textcolor{red}{10^{-8}}
\end{array}\right), \quad
b = \begin{pmatrix} 6 \\ 11 \\ 18 \\ 0 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 0 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_thresholds.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Search of the pivots

The best candidate of column 0 inside the first tile, in red, is far
smaller than the 3 under it, in blue. `InTile` accepts it, and the
multipliers under the tile reach three million. The two searches of the
whole column take row 3.

$$
A = \left(\begin{array}{cc|cc}
10^{-7} & 1 & 0 & 2 \\
\textcolor{red}{10^{-6}} & 5 & 1 & 0 \\ \hline
1 & 1 & 6 & 1 \\
\textcolor{blue}{3} & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 10 \\ 13 \\ 24 \\ 31 \end{pmatrix}, \quad
x = \begin{pmatrix} 0 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_pivot_search.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Full out-of-tile scan

Under `pivot_search = InTile`, column 0 has no acceptable pivot inside
its tile. Two rows below can provide one: the first acceptable, in red,
or the largest, in blue.

$$
A = \left(\begin{array}{cc|cc}
10^{-12} & 1 & 0 & 2 \\
2 \cdot 10^{-12} & 5 & 1 & 0 \\ \hline
\textcolor{red}{10^{-6}} & 1 & 6 & 1 \\
\textcolor{blue}{3} & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 10 \\ 13 \\ 24 \\ 31 \end{pmatrix}, \quad
x = \begin{pmatrix} 0 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_first_acceptable.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Relative pivot threshold

Column 0 holds 3 in place, below the 4 of row 1. The default threshold,
1, takes the largest candidate and swaps the two rows. A threshold of 0.1
keeps the row in place, since 3 reaches a tenth of 4: no row moves at
all. The multipliers may then reach 10.

$$
A = \left(\begin{array}{cc|cc}
\textcolor{red}{3} & 1 & 0 & 0 \\
4 & 6 & 1 & 0 \\ \hline
0 & 1 & 5 & 1 \\
0 & 0 & 1 & 4
\end{array}\right), \quad
b = \begin{pmatrix} 5 \\ 19 \\ 21 \\ 19 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_pivot_threshold.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## No forced unrolling

The same solve with and without the unroll pragmas: bitwise identical
factors and solution, when the compiler contracts multiply-adds alike
in both (see {doc}`../index`).

$$
A = \left(\begin{array}{cc|cc}
4 & 1 & 0 & 2 \\
1 & 5 & 1 & 0 \\ \hline
0 & 1 & 6 & 1 \\
2 & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_unroll.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Column-major layout

The matrix stored column by column, as one system of a batch of 3.
The solver factors the stored array, A^T, and solves through the
transposed factors. The stride does the rest. A is not symmetric here:
a solve of A^T x = b would give another x.

$$
A = \left(\begin{array}{cc|cc}
4 & 1 & 0 & 2 \\
2 & 5 & 1 & 0 \\ \hline
0 & 1 & 6 & 1 \\
1 & 0 & 3 & 7
\end{array}\right)
\ \text{stored row by row as}\ 
A^{\mathsf T} = \begin{pmatrix}
4 & 2 & 0 & 1 \\
1 & 5 & 1 & 0 \\
0 & 1 & 6 & 3 \\
2 & 0 & 1 & 7
\end{pmatrix}, \quad
b = \begin{pmatrix} 14 \\ 15 \\ 24 \\ 38 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_layout.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Two configurations on one factorization

The factorization runs in tiles of 4, the substitution in tiles of 3.
The two configurations have the same format of the factors: the
`static_assert` checks it.

$$
\left(\begin{array}{cccc|cc}
8 & 1 & 0 & 0 & 2 & 0 \\
1 & 8 & 1 & 0 & 0 & 2 \\
0 & 1 & 8 & 1 & 0 & 0 \\
0 & 0 & 1 & 8 & 1 & 0 \\ \hline
2 & 0 & 0 & 1 & 8 & 1 \\
0 & 2 & 0 & 0 & 1 & 8
\end{array}\right)
\qquad
\left(\begin{array}{ccc|ccc}
8 & 1 & 0 & 0 & 2 & 0 \\
1 & 8 & 1 & 0 & 0 & 2 \\
0 & 1 & 8 & 1 & 0 & 0 \\ \hline
0 & 0 & 1 & 8 & 1 & 0 \\
2 & 0 & 0 & 1 & 8 & 1 \\
0 & 2 & 0 & 0 & 1 & 8
\end{array}\right)
$$

$$
b = \begin{pmatrix} 20 \\ 32 \\ 30 \\ 40 \\ 52 \\ 57 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \\ 5 \\ 6 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_factor_format.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Scalar types

The same system in `float` and in `long double`.

$$
A = \left(\begin{array}{ccc|c}
4 & 1 & 0 & 2 \\
1 & 5 & 1 & 0 \\
0 & 1 & 6 & 1 \\ \hline
2 & 0 & 1 & 7
\end{array}\right), \quad
b = \begin{pmatrix} 14 \\ 14 \\ 24 \\ 33 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_scalar_types.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```

## Solver constants

The tile grid and the knobs, read back from the solver type.

$$
A = \left(\begin{array}{cccc|cc}
8 & 1 & 0 & 0 & 2 & 0 \\
1 & 8 & 1 & 0 & 0 & 2 \\
0 & 1 & 8 & 1 & 0 & 0 \\
0 & 0 & 1 & 8 & 1 & 0 \\ \hline
2 & 0 & 0 & 1 & 8 & 1 \\
0 & 2 & 0 & 0 & 1 & 8
\end{array}\right), \quad
b = \begin{pmatrix} 20 \\ 32 \\ 30 \\ 40 \\ 52 \\ 57 \end{pmatrix}, \quad
x = \begin{pmatrix} 1 \\ 2 \\ 3 \\ 4 \\ 5 \\ 6 \end{pmatrix}
$$

```{literalinclude} ../../../snippets/tiled_lupp/config_constants.cpp
:language: cpp
:start-after: // snippet begin
:end-before: // snippet end
:dedent: 4
```
