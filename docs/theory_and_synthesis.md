# Revisiting the Bradley-Terry Model in Reward Modeling

#### 1. Basic Definitions

In reward modeling, we use the Bradley-Terry model to learn a scoring function that correctly ranks positive and negative samples. For each sample pair:

- $e_i^+$ represents the embedding vector of the positive sample
- $e_i^-$ represents the embedding vector of the negative sample
- $\theta$ represents the model's parameter vector


For a single sample pair, since we always want the positive sample to have a higher score than the negative sample, the label is $y_i = 1$. The loss function for a single sample pair is:

$$
\ell(\theta) = -\ln \sigma\Bigl(\theta^\top (e_i^+ - e_i^-)\Bigr)
$$

where:
- $\sigma(x) = \frac{1}{1 + e^{-x}}$ is the sigmoid function
- $\theta^\top (e_i^+ - e_i^-)$ represents the score difference between positive and negative samples

For a training set containing $n$ sample pairs, the overall loss function is:

$$
L(\theta) = -\sum_{i=1}^n \ln \sigma\Bigl(\theta^\top (e_i^+ - e_i^-)\Bigr)
$$


Delta ($\Delta$) is defined as the gap between the loss achieved by the trained model and the global optimal loss:

$$
\Delta = L\bigl(\theta_{\text{fitted}}\bigr) - L\bigl(\theta^*\bigr)
$$

where:
- $\theta_{\text{fitted}}$ represents the model parameters obtained after training
- $\theta^*$ represents the ideal parameters that achieve the global minimum loss

#### 2. Theoretical Generalization Bounds

Below is one way to write down the formal bound given in Proposition 9 in ICLR 2025 paper [1]. In our setting, we assume that for each pair the positive embedding $e_i^+$ is truly better than the negative embedding $e_i^-$ with a true reward difference

$$
\Delta r = r(e_i^+) - r(e_i^-)>0.
$$

Then, under appropriate regularity conditions, Proposition 9 shows that if the empirical (annotation) risk is bounded by $\epsilon$, the probability that our learned reward function $\hat{r}$ misorders a random pair is bounded by a quantity that depends on both $\epsilon$ and $\Delta r$. One may obtain a bound of the form

$$
\mathcal{E}_{gen} = \Pr\Bigl[\hat{r}(e^+) \leq \hat{r}(e^-)\Bigr] \;\leq\; C\left(\frac{\epsilon}{\Delta r} + \sqrt{\frac{\epsilon \ln(1/\delta)}{\Delta r^2}}\right),
$$

which holds with probability at least $1-\delta$ (over the randomness of the training data), where:

- $\epsilon$ is the training (annotation) error, i.e. the risk on the finite sample,
- $\Delta r$ is the true reward gap between positive and negative samples,
- $C$ is a constant that depends on problem-specific parameters (such as properties of the reward function class or data distribution),
- $\delta$ is the confidence level parameter.

In words, this formula tells us that if the training risk $\epsilon$ is small and the true reward gap $\Delta r$ is large, then—with high probability—the learned reward function $\hat{r}$ will rank a random positive-negative pair correctly. The bound quantifies how the generalization error $\mathcal{E}_{gen}$ decays as $\epsilon$ decreases and $\Delta r$ increases.

Indeed, we can interpret the misranking probability $\mathcal{E}_{gen} = \Pr[\hat{r}(e^+) \leq \hat{r}(e^-)]$ as a form of generalization error. While the empirical risk $\epsilon$ measures how well our model fits the training data (annotation dataset), this generalization error quantifies how well our learned reward function generalizes to unseen data pairs from the same distribution. The bound effectively connects the training performance ($\epsilon$) to the expected performance on the broader population.

#### 3. Optimization Objective

Our primary goal in reward modeling is to minimize this generalization error bound. From the inequality, we can see that to lower the bound on $\mathcal{E}_{gen}$, we should:

1. Reduce the empirical risk $\epsilon$ on the training data through better model fitting
2. Work with data that has larger true reward gaps $\Delta r$ between positive and negative samples
3. Select an appropriate confidence level $\delta$ based on the application requirements

Intuitively, this makes sense: better training performance and more clearly distinguished positive/negative samples lead to reward models that generalize better to unseen data. The bound gives us a mathematical framework to understand these tradeoffs and guide our reward modeling approach.

[1] Sun, Hao, Yunyi Shen, and Jean-Francois Ton. "Rethinking bradley-terry models in preference-based reward modeling: Foundations, theory, and alternatives." ICLR 2025.

# Linear Interpolation for pairwise samples synthesis.

In practical applications, we often need to expand training data to improve the model's generalization capability. Here we prove that under a linear reward model, positive and negative samples generated through linear interpolation maintain their original ranking relationship.

#### 1 Problem Setup

We assume:

- **Reward model:**  
  $$ r_\theta(x) = \mathbf{w}^T x, \quad \mathbf{w} \in \mathbb{R}^d $$

- **Given conditions:**  
  Given embeddings:  
  - Prompt embedding: $\mathbf{e}^{\text{prompt}}$  
  - Positive answer embedding: $\mathbf{e}^{+}$  
  - Negative answer embedding: $\mathbf{e}^{-}$  
  
  Such that:  
  $$r_{\theta^*}(\mathbf{e}^{+}) = \mathbf{w^*}^T \mathbf{e}^{+} > \mathbf{w^*}^T \mathbf{e}^{-} = r_{\theta^*}(\mathbf{e}^{-})$$
  
  Where $\theta^*$ (or equivalently $\mathbf{w^*}$) represents the optimal parameters of the reward model.

  Additionally, we can assume that with the optimal parameters $\theta^*$, the positive answer is also ranked higher than the prompt itself:
  $$r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{\text{prompt}})$$
  
  This is a reasonable assumption since a good response should improve upon the initial prompt.

- **Linear interpolation definition:**  
  For $\lambda \in [0,1]$, we define synthetic embeddings as:  
  $$\mathbf{e}^{\text{synth}}(x) = (1-\lambda) \,\mathbf{e}^{\text{prompt}} + \lambda \,\mathbf{e}^{x}, \quad x\in\{+,-\}$$

Our goal is to prove that for any $\lambda \in (0,1]$:
$$r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(+)\bigr) > r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(-)\bigr)$$

#### 2 Proof: When Does Linear Interpolation Preserve Rankings?

Let's examine a more general problem: under what conditions on $\lambda$ can we guarantee that 
$$r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(+)\bigr) > r_{\theta^*}\bigl(\mathbf{e}^{-}\bigr)$$

In other words, when will the synthetic positive example score higher than the original negative example?

##### 2.1 Setting Up the Problem

Our known conditions are:
- $r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{-})$ (positive scores higher than negative)
- $r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{\text{prompt}})$ (positive scores higher than prompt)

Note that we do not assume $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) \geq r_{\theta^*}(\mathbf{e}^{-})$; it's possible that $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) < r_{\theta^*}(\mathbf{e}^{-})$.

##### 2.2 Computing the Score of the Synthetic Positive Example

Using linearity of the reward function:
$$r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(+)\bigr) = r_{\theta^*}\bigl((1-\lambda)\mathbf{e}^{\text{prompt}} + \lambda\mathbf{e}^{+}\bigr) = (1-\lambda)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda r_{\theta^*}(\mathbf{e}^{+})$$

We want to determine when:
$$(1-\lambda)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{-})$$

##### 2.3 Deriving the Condition on $\lambda$

Rearranging the inequality:
$$(1-\lambda)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{-})$$
$$r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda(r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})) > r_{\theta^*}(\mathbf{e}^{-})$$
$$\lambda(r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})) > r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})$$

Since $r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{\text{prompt}})$ (from our assumption), we can divide both sides by $(r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}}))$:
$$\lambda > \frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}$$

##### 2.4 Analyzing the Condition

Let's define $\lambda_{\text{threshold}} = \frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}$

Two cases arise:

1. **Case 1: $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) \geq r_{\theta^*}(\mathbf{e}^{-})$ (prompt scores at least as high as negative)**
   In this case, $\lambda_{\text{threshold}} \leq 0$. Since $\lambda \in (0,1]$, we always have $\lambda > \lambda_{\text{threshold}}$. Therefore:
   $$r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(+)\bigr) > r_{\theta^*}\bigl(\mathbf{e}^{-}\bigr) \quad \forall \lambda \in (0,1]$$

2. **Case 2: $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) < r_{\theta^*}(\mathbf{e}^{-})$ (negative scores higher than prompt)**
   In this case, $\lambda_{\text{threshold}} > 0$. We need:
   $$\lambda > \lambda_{\text{threshold}} = \frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}$$
   
   If $\lambda_{\text{threshold}} > 1$, then no value of $\lambda \in (0,1]$ can satisfy our requirement. However, we can show that $\lambda_{\text{threshold}} \leq 1$:
   
   From $r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{-})$ and $r_{\theta^*}(\mathbf{e}^{+}) > r_{\theta^*}(\mathbf{e}^{\text{prompt}})$, we have:
   $$\frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})} \leq \frac{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})} = 1$$
   
   Therefore, we need:
   $$\lambda > \lambda_{\text{threshold}} = \frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})} \quad \text{and} \quad \lambda \in (0,1]$$

##### 2.5 Conclusion of the Analysis

To guarantee that $r_{\theta^*}\bigl(\mathbf{e}^{\text{synth}}(+)\bigr) > r_{\theta^*}\bigl(\mathbf{e}^{-}\bigr)$:

- If $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) \geq r_{\theta^*}(\mathbf{e}^{-})$:
  All values $\lambda \in (0,1]$ ensure that the synthetic positive example scores higher than the negative example.

- If $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) < r_{\theta^*}(\mathbf{e}^{-})$:
  Only values $\lambda \in (\lambda_{\text{threshold}},1]$ where $\lambda_{\text{threshold}} = \frac{r_{\theta^*}(\mathbf{e}^{-})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+})-r_{\theta^*}(\mathbf{e}^{\text{prompt}})}$ ensure that the synthetic positive example scores higher than the negative example.


#### 3. Impact of Quality Gap Between Positive and Negative Examples

The quality difference between positive and negative examples is a critical factor in reward modeling and significantly influences the optimal choice of $\lambda$. Let's explore this aspect in greater depth:

##### 3.1 Characterizing the Quality Gap

The gap between positive and negative examples can be quantified as $\Delta r = r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{-})$. This gap varies across datasets and can significantly impact model training and generalization error $\mathcal{E}_{gen}$:

1. **Large Gap ($\Delta r \gg 0$)**:
   - Easy discrimination between positive and negative examples
   - Model can learn clear decision boundaries
   - Examples represent distinct quality levels (e.g., expert vs. clearly incorrect responses)

2. **Small Gap ($\Delta r > 0$ but small)**:
   - More challenging discrimination tasks
   - Subtle quality differences
   - Examples might differ in nuanced ways (e.g., two reasonable answers where one is slightly better)

##### 3.2 Expanding Pairs through Interpolation

Using linear interpolation, we can expand each original pair into four distinct pairs, enriching the training data while maintaining the desired ranking relationships:

1. **(Original+, Original-)**: The original annotated pair
2. **(Synthetic+, Original-)**: Synthetic positive vs. original negative
3. **(Original+, Synthetic-)**: Original positive vs. synthetic negative
4. **(Synthetic+, Synthetic-)**: Synthetic positive vs. synthetic negative

Where:
- Synthetic+ = $(1-\lambda_p)\mathbf{e}^{\text{prompt}} + \lambda_p\mathbf{e}^{+}$
- Synthetic- = $(1-\lambda_n)\mathbf{e}^{\text{prompt}} + \lambda_n\mathbf{e}^{-}$

This quadratic expansion of training data helps the model learn more robust decision boundaries by presenting multiple variations of the same underlying preference relationship.

##### 3.3 Lambda's Effect on Generalization Error Bounds

The choice of $\lambda$ values directly influences the generalization error bounds in reward modeling. Let's analyze this relationship:

1. **Mathematical Framework**

   Recall our earlier bound from Section 2:
   $$\mathcal{E}_{gen} = \Pr\Bigl[\hat{r}(e^+) \leq \hat{r}(e^-)\Bigr] \;\leq\; C\left(\frac{\epsilon}{\Delta r} + \sqrt{\frac{\epsilon \ln(1/\delta)}{\Delta r^2}}\right)$$

   For synthetic examples, the effective reward gap becomes:
   $$\Delta r_{\text{synth}} = r_{\theta^*}(\mathbf{e}^{\text{synth}}(+)) - r_{\theta^*}(\mathbf{e}^{\text{synth}}(-))$$

   For the case of comparing synthetic positive to original negative:
   $$\Delta r_{\text{synth-orig}} = r_{\theta^*}(\mathbf{e}^{\text{synth}}(+)) - r_{\theta^*}(\mathbf{e}^{-})$$

2. **Impact on Reward Gap**

   For the synthetic positive vs. original negative pair:
   $$\Delta r_{\text{synth-orig}} = (1-\lambda_p)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda_p r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{-})$$

   This can be rewritten as:
   $$\Delta r_{\text{synth-orig}} = \lambda_p \Delta r + (1-\lambda_p)(r_{\theta^*}(\mathbf{e}^{\text{prompt}}) - r_{\theta^*}(\mathbf{e}^{-}))$$

   Similarly, for the other pair combinations:
   
   Original positive vs. synthetic negative:
   $$\Delta r_{\text{orig-synth}} = r_{\theta^*}(\mathbf{e}^{+}) - (1-\lambda_n)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) - \lambda_n r_{\theta^*}(\mathbf{e}^{-})$$
   $$\Delta r_{\text{orig-synth}} = \Delta r + (1-\lambda_n)(r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{\text{prompt}}))$$

   Synthetic positive vs. synthetic negative:
   $$\Delta r_{\text{synth-synth}} = (1-\lambda_p)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda_p r_{\theta^*}(\mathbf{e}^{+}) - (1-\lambda_n)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) - \lambda_n r_{\theta^*}(\mathbf{e}^{-})$$
   $$\Delta r_{\text{synth-synth}} = \lambda_p r_{\theta^*}(\mathbf{e}^{+}) - \lambda_n r_{\theta^*}(\mathbf{e}^{-}) + (\lambda_n-\lambda_p)r_{\theta^*}(\mathbf{e}^{\text{prompt}})$$

3. **Generalization Error Implications**

   Since the generalization error bound is inversely proportional to $\Delta r$, we can see that:

   - **For synthetic+ vs. original-**: If $\lambda_p$ is too small and $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) < r_{\theta^*}(\mathbf{e}^{-})$, then $\Delta r_{\text{synth-orig}}$ could be smaller than the original $\Delta r$, leading to higher $\mathcal{E}_{gen}$ and weaker generalization guarantees.

   - **For original+ vs. synthetic-**: Typically has a larger $\Delta r$ than the original pair if $\lambda_n < 1$, leading to lower $\mathcal{E}_{gen}$ and stronger generalization guarantees.

   - **For synthetic+ vs. synthetic-**: The generalization error $\mathcal{E}_{gen}$ depends on the relationship between $\lambda_p$, $\lambda_n$, and the relative values of $r_{\theta^*}(\mathbf{e}^{+})$, $r_{\theta^*}(\mathbf{e}^{-})$, and $r_{\theta^*}(\mathbf{e}^{\text{prompt}})$.

4. **Optimal Lambda Selection for Minimizing Generalization Error**

   To minimize the generalization error $\mathcal{E}_{gen}$ across all four pair types:

   - Set $\lambda_p$ high enough to ensure $\Delta r_{\text{synth-orig}} > 0$ even when $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) < r_{\theta^*}(\mathbf{e}^{-})$
   - Choose $\lambda_n < \lambda_p$ to ensure $\Delta r_{\text{synth-synth}} > 0$
   - For challenging cases where the original $\Delta r$ is small, use higher values for both $\lambda_p$ and $\lambda_n$, but maintain $\lambda_p > \lambda_n$

5. **Theoretical Result**

   For an optimal generalization error bound with the expanded pairs, the following conditions on $\lambda$ values minimize the worst-case generalization error $\mathcal{E}_{gen}$:

   - $\lambda_p > \max\left(\frac{r_{\theta^*}(\mathbf{e}^{-}) - r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{\text{prompt}})}, 0\right)$
   - $\lambda_n < \min\left(\frac{\lambda_p \cdot r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{-}) + (\lambda_p-1)r_{\theta^*}(\mathbf{e}^{\text{prompt}})}{r_{\theta^*}(\mathbf{e}^{\text{prompt}}) - r_{\theta^*}(\mathbf{e}^{-})}, 1\right)$ if $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) > r_{\theta^*}(\mathbf{e}^{-})$
   - $\lambda_n > 0$ if $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) \leq r_{\theta^*}(\mathbf{e}^{-})$

By carefully selecting $\lambda_p$ and $\lambda_n$ values according to these principles, we can generate synthetic examples that maintain or even improve the generalization error bounds compared to training on only the original data pairs.

##### 4.2 Lambda Selection Based on Quality Gap

The quality gap directly influences how we should choose $\lambda$ values:

1. **For Large Gaps**:
   - More flexibility in choosing $\lambda$ values
   - Even with smaller $\lambda$ values, the synthetic positive example is likely to maintain sufficient distance from negative examples
   - Can focus more on diversity of synthetic examples
   - Mathematical justification: When $\Delta r$ is large, $\lambda_{\text{threshold}}$ tends to be smaller (assuming fixed prompt quality), giving a wider range of valid $\lambda$ values
   - Results in lower generalization error $\mathcal{E}_{gen}$ due to larger effective $\Delta r$ values

2. **For Small Gaps**:
   - Need higher $\lambda$ values to maintain clear distinction
   - Synthetic examples should stay closer to the original positive examples
   - Risk of creating ambiguous examples increases with smaller $\lambda$
   - Mathematical justification: When $\Delta r$ is small, even slight mixing with prompt embeddings might push synthetic examples too close to the decision boundary
   - Requires careful $\lambda$ selection to avoid increased generalization error $\mathcal{E}_{gen}$

#### 5 Embedding Space Geometry and Implications for Lambda Selection

Recent empirical analysis of embedding geometry provides important insights for lambda selection in reward modeling. The analysis measured where prompt embeddings ($\mathbf{e}^{\text{prompt}}$) are positioned relative to positive ($\mathbf{e}^{+}$) and negative ($\mathbf{e}^{-}$) embeddings.

##### 5.1 Projection Analysis Methodology

The analysis uses a projection ratio to determine the relative position of prompt embeddings:

1. Compute the direction vector from positive to negative:
   $$\vec{d} = \mathbf{e}^{-} - \mathbf{e}^{+}$$

2. Project the vector from positive to prompt onto this direction:
   $$\text{proj-scalar} = (\mathbf{e}^{\text{prompt}} - \mathbf{e}^{+}) \cdot \frac{\vec{d}}{||\vec{d}||}$$

3. Normalize to get a unitless ratio:
   $$\text{projection-ratio} = \frac{(\mathbf{e}^{\text{prompt}} - \mathbf{e}^{+}) \cdot \vec{d}}{||\vec{d}||^2}$$

This projection ratio indicates:
- **0**: Prompt is exactly at the positive embedding
- **1**: Prompt is exactly at the negative embedding
- **< 0**: Prompt is beyond the positive (on the "positive side")
- **> 1**: Prompt is beyond the negative (on the "negative side")
- **[0, 1]**: Prompt is between positive and negative embeddings

##### 5.2 Empirical Findings

A large-scale analysis of embeddings revealed:

- Mean projection ratio: 0.5307
- Median projection ratio: 0.5282
- Standard deviation: 2.8874
- Distribution of samples:
  - 4.00% of prompts lie beyond the positive side (ratio < 0)
  - 90.03% lie between positive and negative (0 ≤ ratio ≤ 1)
  - 5.96% lie beyond the negative side (ratio > 1)
  - 46.75% are closer to positive than negative
  - 52.97% are closer to negative than positive
  - 0.28% are equidistant

#### 6 How Synthetic Samples Reduce Generalization Error Bounds

The fundamental question is: how exactly do synthetic samples help reduce the generalization error bound in reward modeling? Here we provide a systematic analysis of this mechanism.

##### 6.1 Mathematical Analysis of Error Bound Reduction

Recall our generalization error bound from Section 2:

$$\mathcal{E}_{gen} = \Pr\Bigl[\hat{r}(e^+) \leq \hat{r}(e^-)\Bigr] \;\leq\; C\left(\frac{\epsilon}{\Delta r} + \sqrt{\frac{\epsilon \ln(1/\delta)}{\Delta r^2}}\right)$$

While this expression doesn't explicitly include the sample size, classical statistical learning theory tells us that the empirical risk $\epsilon$ is related to the number of training samples $n$. A more complete expression of the bound would be:

$$\mathcal{E}_{gen} \leq C\left(\frac{\epsilon(n)}{\Delta r} + \sqrt{\frac{\ln(1/\delta)}{n\Delta r^2}}\right)$$

where $\epsilon(n)$ typically decreases at a rate of $O(1/\sqrt{n})$ as the number of samples increases. This is because with more samples, our empirical risk becomes a better estimate of the true risk.

Synthetic samples contribute to reducing this bound through three primary mechanisms:

1. **Increased Training Data Volume**

   According to statistical learning theory, increasing the number of training samples from $n$ to $kn$ (where $k$ is the number of synthetic pairs generated per original pair) directly impacts the generalization error bound:
   
   $$\mathcal{E}_{gen} \leq C\left(\frac{\epsilon(kn)}{\Delta r} + \sqrt{\frac{\ln(1/\delta)}{kn\Delta r^2}}\right)$$
   
   The second term clearly reduces by a factor of $\sqrt{k}$. The first term also decreases as $\epsilon(kn)$ is typically smaller than $\epsilon(n)$.
   
   This improvement assumes that synthetic pairs maintain the correct preference relationships and provide meaningful training signal.

2. **Variance Reduction**

   The empirical risk $\epsilon$ is estimated with variance that decreases as more data is available. If we denote the variance of the empirical risk on $n$ samples as $\text{Var}(\epsilon(n))$, then with synthetic examples:
   
   $$\text{Var}(\epsilon(kn)) \approx \frac{\text{Var}(\epsilon(n))}{k}$$
   
   This reduced variance directly contributes to more reliable generalization bounds.

3. **Effective Reward Gap Magnification**

   Most crucially, with careful selection of $\lambda$ values, we can actually increase the effective reward gap in our training data.
   
   For a original positive-negative pair with reward gap $\Delta r$, we can create synthetic pairs with:
   
   - Original+ vs. Synthetic-: Here, the reward gap becomes:
     $$\Delta r_{\text{orig-synth}} = r_{\theta^*}(\mathbf{e}^{+}) - r_{\theta^*}(\mathbf{e}^{\text{synth}}(-))$$
     $$= r_{\theta^*}(\mathbf{e}^{+}) - [(1-\lambda_n)r_{\theta^*}(\mathbf{e}^{\text{prompt}}) + \lambda_n r_{\theta^*}(\mathbf{e}^{-})]$$
     
     If $r_{\theta^*}(\mathbf{e}^{\text{prompt}}) > r_{\theta^*}(\mathbf{e}^{-})$, then for $\lambda_n < 1$:
     $$\Delta r_{\text{orig-synth}} > \Delta r$$
     
     This means the synthetic pair has a larger reward gap than the original pair, directly reducing the generalization error bound.

##### 6.2 Mathematical Guarantee for Synthetic Sample Effectiveness

For synthetic samples to be effective in reducing generalization error, they must provide meaningful training signal rather than just adding noise. The most fundamental assumption that guarantees this is the linearity of the reward model.

Consider a linear reward model where:
$$r_\theta(e) = e \cdot v$$

where $e$ is an embedding vector and $v$ is the weight vector (corresponding to $\theta$).

Given two embeddings $e_1$ and $e_2$ with scores:
$$s_1 = e_1 \cdot v, \quad s_2 = e_2 \cdot v.$$

If we create a synthetic embedding using linear interpolation:
$$e_{mix} = \lambda e_1 + (1-\lambda) e_2,$$

Then the score of this synthetic embedding is:
$$s_{mix} = e_{mix} \cdot v = \lambda (e_1 \cdot v) + (1-\lambda)(e_2 \cdot v) = \lambda s_1 + (1-\lambda) s_2.$$

This demonstrates a critical property: **when the reward model is linear, the ground truth reward of a synthetic embedding is exactly the linear interpolation of the ground truth rewards of the original embeddings**.

This property provides the mathematical foundation for why synthetic samples aren't just adding noise but actually contain meaningful information about the underlying reward function:

1. **Preservation of reward ordering**: If $s_1 > s_2$, then for any $\lambda > 0.5$, we have $s_{mix} > (s_1 + s_2)/2$, meaning the synthetic sample maintains the correct relative ordering toward the higher-scored embedding.

2. **Convexity of the embedding space**: The linear interpolation assumes that the embedding space is convex in terms of rewards - points along a line between two embeddings have rewards that vary continuously between the rewards of the endpoints.


This guarantees that in linear reward models, synthetic samples through interpolation provide valid training signals that are consistent with the true reward function, making them effective for improving generalization.

For non-linear reward models, the effectiveness of linear interpolation for synthetic samples depends on the degree of local linearity in the embedding space. If the reward function is approximately linear within the region where interpolation occurs, then synthetic samples remain effective, though perhaps with some degradation in the quality of the training signal.

## Synthesis with VAE

In this section, we explore how to use Variational Autoencoders (VAE) to synthesize new training pairs for reward modeling. The process consists of three main steps:

1. Training a VAE model to learn the latent representations of positive and negative samples
2. Generating new samples by adding noise in the latent space
3. Training the Bradley-Terry reward model on both original and synthesized samples

### 1. VAE Architecture

We use a shared VAE architecture that consists of:
- A shared encoder for both positive and negative samples
- Separate mean and variance layers for positive and negative samples
- A shared decoder for both positive and negative samples

#### Mathematical Formulation

Let $\mathcal{X} = \{\mathbf{x}_i^+, \mathbf{x}_i^-\}_{i=1}^N$ denote a dataset of positive and negative embedding pairs. Our shared VAE model consists of a shared encoder $f_{\phi}$ that maps both positive and negative embeddings to a common hidden space, followed by separate projection layers for mean and variance parameters, and a shared decoder $g_{\theta}$ that reconstructs the original embeddings from the latent space.

The encoding process is defined as:

$$\mathbf{h}_i^+ = f_{\phi}(\mathbf{x}_i^+), \quad \mathbf{h}_i^- = f_{\phi}(\mathbf{x}_i^-)$$

where $\mathbf{h}_i^+$ and $\mathbf{h}_i^-$ are the hidden representations for positive and negative samples, respectively. The encoder $f_{\phi}$ is implemented as a sequence of linear layers with ReLU activation and batch normalization.

The latent space parameters are computed using separate projection layers:

$$\mu_i^+ = \mathbf{W}_{\mu^+}\mathbf{h}_i^+ + \mathbf{b}_{\mu^+}, \quad \log(\sigma_i^+)^2 = \mathbf{W}_{\sigma^+}\mathbf{h}_i^+ + \mathbf{b}_{\sigma^+}$$

$$\mu_i^- = \mathbf{W}_{\mu^-}\mathbf{h}_i^- + \mathbf{b}_{\mu^-}, \quad \log(\sigma_i^-)^2 = \mathbf{W}_{\sigma^-}\mathbf{h}_i^- + \mathbf{b}_{\sigma^-}$$

where $\mu_i^+$ and $\mu_i^-$ are the mean vectors, and $\sigma_i^+$ and $\sigma_i^-$ are the standard deviation vectors for the positive and negative samples, respectively.

The latent representations are sampled using the reparameterization trick:

$$\mathbf{z}_i^+ = \mu_i^+ + \epsilon_i^+ \odot \exp(0.5 \cdot \log(\sigma_i^+)^2), \quad \epsilon_i^+ \sim \mathcal{N}(0, \mathbf{I})$$

$$\mathbf{z}_i^- = \mu_i^- + \epsilon_i^- \odot \exp(0.5 \cdot \log(\sigma_i^-)^2), \quad \epsilon_i^- \sim \mathcal{N}(0, \mathbf{I})$$

where $\epsilon_i^+$ and $\epsilon_i^-$ are random noise vectors sampled from a standard normal distribution.

The decoder $g_{\theta}$ maps the latent representations back to the embedding space:

$$\hat{\mathbf{x}}_i^+ = g_{\theta}(\mathbf{z}_i^+), \quad \hat{\mathbf{x}}_i^- = g_{\theta}(\mathbf{z}_i^-)$$

The model is trained by minimizing a combination of three loss terms:

1. **Reconstruction Loss**: Measures the fidelity of the reconstructed embeddings:

$$\mathcal{L}_{\text{recon}} = \frac{1}{N}\sum_{i=1}^N \left[\|\mathbf{x}_i^+ - \hat{\mathbf{x}}_i^+\|^2 + \|\mathbf{x}_i^- - \hat{\mathbf{x}}_i^-\|^2\right]$$

2. **KL Divergence Loss**: Regularizes the latent space to follow a standard normal distribution:

$$\mathcal{L}_{\text{KL}} = -\frac{1}{2N}\sum_{i=1}^N \sum_{j=1}^d \left[1 + \log(\sigma_{ij}^+)^2 - (\mu_{ij}^+)^2 - (\sigma_{ij}^+)^2 + 1 + \log(\sigma_{ij}^-)^2 - (\mu_{ij}^-)^2 - (\sigma_{ij}^-)^2\right]$$

where $d$ is the dimensionality of the latent space.

3. **Contrastive Loss**: Maximizes the Wasserstein distance between the distributions of positive and negative samples in the latent space:

$$\mathcal{L}_{\text{contrast}} = -\frac{1}{N}\sum_{i=1}^N \text{W}_2(\mathcal{N}(\mu_i^+, \text{diag}(\exp(\log(\sigma_i^+)^2))), \mathcal{N}(\mu_i^-, \text{diag}(\exp(\log(\sigma_i^-)^2))))$$

where $\text{W}_2$ is the 2-Wasserstein distance between two Gaussian distributions, defined as:

$$\text{W}_2^2(\mathcal{N}(\mu_1, \Sigma_1), \mathcal{N}(\mu_2, \Sigma_2)) = \|\mu_1 - \mu_2\|^2 + \text{Tr}(\Sigma_1 + \Sigma_2 - 2(\Sigma_1^{1/2}\Sigma_2\Sigma_1^{1/2})^{1/2})$$

The total loss function is:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{recon}} + \beta \cdot \mathcal{L}_{\text{KL}} + \gamma \cdot \mathcal{L}_{\text{contrast}}$$

where $\beta$ and $\gamma$ are hyperparameters that control the trade-off between the different loss terms.

### 2. Sample Synthesis via Latent Space Manipulation

Our approach to sample synthesis leverages the learned latent representations of the VAE to generate new positive and negative sample pairs. The synthesis process consists of three main steps: encoding, latent space manipulation, and decoding.

**Encoding to Latent Space**

Given a dataset of positive and negative embedding pairs $\mathcal{X} = \{\mathbf{x}_i^+, \mathbf{x}_i^-\}_{i=1}^N$, we first encode these embeddings into the latent space using the trained VAE model. For the shared VAE architecture, this process is defined as:

$$\mathbf{z}_i^+ = \mu_i^+ + \epsilon_i^+ \odot \exp(0.5 \cdot \log(\sigma_i^+)^2), \quad \epsilon_i^+ \sim \mathcal{N}(0, \mathbf{I})$$

$$\mathbf{z}_i^- = \mu_i^- + \epsilon_i^- \odot \exp(0.5 \cdot \log(\sigma_i^-)^2), \quad \epsilon_i^- \sim \mathcal{N}(0, \mathbf{I})$$

where $\mu_i^+$ and $\mu_i^-$ are the mean vectors, and $\sigma_i^+$ and $\sigma_i^-$ are the standard deviation vectors for the positive and negative samples, respectively.

**Latent Space Manipulation**

To generate new samples, we introduce controlled noise in the latent space. For each original sample, we generate $n_{\text{noise}}$ noisy versions by adding Gaussian noise with standard deviation $\sigma_{\text{noise}}$:

$$\mathbf{z}_{i,j}^+ = \mathbf{z}_i^+ + \delta_{i,j}^+, \quad \delta_{i,j}^+ \sim \mathcal{N}(0, \sigma_{\text{noise}}^2 \mathbf{I})$$

$$\mathbf{z}_{i,j}^- = \mathbf{z}_i^- + \delta_{i,j}^-, \quad \delta_{i,j}^- \sim \mathcal{N}(0, \sigma_{\text{noise}}^2 \mathbf{I})$$

where $j = 1, \ldots, n_{\text{noise}}$.

To ensure that the generated samples maintain the statistical properties of the original data, we evaluate the likelihood of each noisy version under the VAE's learned distribution:

$$\log p(\mathbf{z}_{i,j}^+ | \mu_i^+, \sigma_i^+) = -\frac{1}{2} \left( \sum_{d=1}^D \frac{(z_{i,j,d}^+ - \mu_{i,d}^+)^2}{\exp(\log(\sigma_{i,d}^+)^2)} + \sum_{d=1}^D \log(2\pi \exp(\log(\sigma_{i,d}^+)^2)) \right)$$

$$\log p(\mathbf{z}_{i,j}^- | \mu_i^-, \sigma_i^-) = -\frac{1}{2} \left( \sum_{d=1}^D \frac{(z_{i,j,d}^- - \mu_{i,d}^-)^2}{\exp(\log(\sigma_{i,d}^-)^2)} + \sum_{d=1}^D \log(2\pi \exp(\log(\sigma_{i,d}^-)^2)) \right)$$

where $D$ is the dimensionality of the latent space.

We then select the top $k$ most likely noisy versions for each original sample, where $k$ is a hyperparameter controlling the number of variants to generate.

**Decoding to Embedding Space**

The selected noisy latent representations are decoded back to the original embedding space using the VAE decoder:

$$\hat{\mathbf{x}}_{i,j}^+ = g_{\theta}(\mathbf{z}_{i,j}^+)$$

$$\hat{\mathbf{x}}_{i,j}^- = g_{\theta}(\mathbf{z}_{i,j}^-)$$

where $g_{\theta}$ is the decoder function with parameters $\theta$.

**Pair Generation**

Finally, we generate all possible combinations of the original and synthesized positive and negative samples:

$$\mathcal{X}_{\text{synth}} = \{(\hat{\mathbf{x}}_{i,j}^+, \hat{\mathbf{x}}_{i',j'}^-) | i, i' = 1, \ldots, N, j, j' = 0, \ldots, k\}$$

where $j = 0$ and $j' = 0$ correspond to the original samples.

