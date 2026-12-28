# Fused Row-Wise Softmax

Softmax converts a row of scores into probabilities. In attention, for example, each query has its own row of scores for the keys it can attend to. A fused kernel computes the probabilities directly from that row without placing a separate array of intermediate weights in global memory.

## Why every position needs its neighbors

A larger score should receive a larger share of the total weight. Exponentiation makes the weights positive, and dividing each by their sum makes the shares add up to one. The sum belongs to the entire row, so changing just one score can change every probability in that row.

For an input matrix $x$ with $M$ rows and $N$ columns, let $m_i$ be the maximum of row $i$. The output has the same shape. Each column $j$ receives

$$
\texttt{out}[i,j]=\frac{\exp(x[i,j]-m_i)}{\sum_{k=0}^{N-1}\exp(x[i,k]-m_i)}.
$$

Subtracting the maximum multiplies every original weight by the same factor, $\exp(-m_i)$. This factor cancels between the numerator and denominator. The relative weights stay the same even when the numbers used to compute them become much smaller.

## Where float32 runs out of range

The largest finite float32 value is about $3.4\times10^{38}$. An exponential reaches that limit when its argument is about $88.72$. For comparison, $\exp(50)$ is about $5.18\times10^{21}$ and still fits.

Consider the row $[100,101]$. Both direct exponentials overflow float32. Dividing an infinite weight by an infinite sum produces an undefined result. After shifting by 101, the same calculation uses ordinary small values.

| Score | Shifted score | Weight | Probability |
|---|---|---|---|
| 100 | $-1$ | 0.3679 | 0.2689 |
| 101 | 0 | 1 | 0.7311 |

A row such as $[-201,-200]$ has the opposite problem. Both direct exponentials round to zero in float32, leaving a zero denominator. Shifting by $-200$ gives exactly the same shifted scores and probabilities as the table.

For any nonempty row of finite inputs, at least one shifted score is zero. Its exponential is one, and every other weight lies between zero and one. The denominator therefore stays between one and $N$. Very small weights may still round to zero, but the whole sum cannot disappear.

## One program owns one row

The starter launches $M$ programs. Each program uses its row index and the distance between consecutive row starts to find its inputs. The column positions select individual scores within that row.

There are two reductions. First the program combines the scores into a single maximum. Once the maximum is available, all valid positions can form their shifted weights independently. The second reduction combines those weights into one denominator, which every position in the row uses.

For $x=[1,2,3]$, the maximum is 3. The shifted weights are approximately $[0.1353,0.3679,1]$ and their sum is $1.5032$. Dividing gives $[0.0900,0.2447,0.6652]$ after rounding. A different row in the same matrix gets its own maximum and sum.

## A padded column must carry no weight

The starter rounds the row width up to a power of two. A three-column row occupies four logical positions, leaving one position without an input. That position participates in the tile’s reductions unless its contribution is excluded.

A padded score of zero would add $\exp(0-3)\approx0.0498$ to the denominator in the previous example. The valid outputs would sum to about $0.968$ even if the fourth result were never stored. With all negative scores, the padded zero could also become the maximum.

Negative infinity has the two properties needed here. It cannot beat any finite score, and exponentiating it after the shift gives zero. The output still needs a bounds check because the padded column has no destination.

## What fusion saves

For a full row of $N$ float32 elements, reading the input and writing the probabilities accounts for $8N$ useful bytes. Writing a temporary vector of weights and reading it in a later kernel would add another $8N$ bytes. Each further pass over the original row would add more traffic.

Contiguous columns help neighboring threads access nearby addresses. Within the program, the maximum and sum require communication between threads. The compiler may use registers, warp operations and shared memory to combine partial results. Wider rows also keep more intermediate values live, which can limit how many programs fit on a streaming multiprocessor.

Fusion removes intermediate transfers, but it does not remove the dependencies between the two reductions. For very wide rows a program can instead work through smaller chunks and keep running statistics. The later Online Softmax exercise covers that tradeoff.

## Checks that catch different mistakes

- **Equal scores.** A row of $N$ identical scores should give $1/N$ at every position.
- **A common shift.** Adding the same constant to each score should preserve the probabilities within floating-point accuracy.
- **An incomplete tile.** Check that the valid probabilities still sum to one when the row has three or five columns.
- **Independent rows.** Changing the second row must leave the first row unchanged.