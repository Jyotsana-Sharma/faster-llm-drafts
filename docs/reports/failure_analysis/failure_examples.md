# Rejected tokens, before and after training (greedy)

Tokens in **[brackets]** are positions where the draft's top token differs from the target's, so speculative decoding would reject the draft there. Same target answer for every draft.

## Test prompt 4

**Untrained draft** (5 rejected of 77):

> **[Let]**'s break down the**[ information]** given: ⏎  ⏎ 1.**[ A]****[ book]** costs $4. ⏎ 2. A magazine costs half as much as a book**[.]** Therefore, a magazine costs $4 / 2 = $2. ⏎ 3. A pen costs $1 less than a magazine. Therefore, a pen costs $2 - $1 = $1. ⏎  ⏎ So, the pen costs $1.<|im_end|>


**Standard distillation** (5 rejected of 77):

> Let's break down the**[ information]** given: ⏎  ⏎ 1.**[ A]****[ book]** costs $4. ⏎ 2. A magazine costs half as much as a book**[.]** Therefore, a magazine costs $4 / 2 = $2. ⏎ 3. A pen costs $1 less than a magazine.**[ Therefore]**, a pen costs $2 - $1 = $1. ⏎  ⏎ So, the pen costs $1.<|im_end|>


**Method A (hard mask)** (5 rejected of 77):

> Let's break down the**[ information]** given: ⏎  ⏎ 1.**[ A]****[ book]** costs $4. ⏎ 2. A magazine costs half as much as a book**[.]** Therefore, a magazine costs $4 / 2 = $2. ⏎ 3. A pen costs $1 less than a magazine.**[ Therefore]**, a pen costs $2 - $1 = $1. ⏎  ⏎ So, the pen costs $1.<|im_end|>


**Method B (soft weights)** (5 rejected of 77):

> Let's break down the**[ information]** given: ⏎  ⏎ 1.**[ A]****[ book]** costs $4. ⏎ 2. A magazine costs half as much as a book**[.]** Therefore, a magazine costs $4 / 2 = $2. ⏎ 3. A pen costs $1 less than a magazine.**[ Therefore]**, a pen costs $2 - $1 = $1. ⏎  ⏎ So, the pen costs $1.<|im_end|>

## Test prompt 101

**Untrained draft** (9 rejected of 120):

> **[Let]**'s denote the total number of students at the grade level as \(**[ x]** \). ⏎  ⏎ According to the problem, three-fourths of the students have a desktop computer at home. This means that**[ one]**-fourth of the students do not have a desktop computer**[ at]** home.**[  ⏎  ⏎ ]**We are**[ given]** that 20 students do not have desktop computers. Therefore,**[ we]** can set up the following equation**[: ⏎  ⏎ ]**\[ ⏎ \frac{1}{4} x = 20 ⏎ \] ⏎  ⏎ To find \( x \), we need to solve for \( x \) by**[ multiplying]** both sides of the equation by 4


**Standard distillation** (7 rejected of 120):

> Let's denote the total number of students at the grade level as \(**[ x]** \). ⏎  ⏎ According to the problem, three-fourths of the students have a desktop computer**[ at]** home. This means that**[ one]**-fourth of the students do not have a desktop computer**[ at]** home.**[  ⏎  ⏎ ]**We are**[ given]** that 20 students do not have desktop computers. Therefore, we can set up the following equation: ⏎  ⏎ \[ ⏎ \frac{1}{4} x = 20 ⏎ \] ⏎  ⏎ To find \( x \), we need to solve for \( x \**[)]** by multiplying both sides of the equation by 4


**Method A (hard mask)** (7 rejected of 120):

> Let's denote the total number of students at the grade level as \(**[ x]** \). ⏎  ⏎ According to the problem, three-fourths of the students have a desktop computer**[ at]** home. This means that**[ one]**-fourth of the students do not have a desktop computer**[ at]** home.**[  ⏎  ⏎ ]**We are**[ given]** that 20 students do not have desktop computers. Therefore, we can set up the following equation: ⏎  ⏎ \[ ⏎ \frac{1}{4} x = 20 ⏎ \] ⏎  ⏎ To find \( x \), we need to solve for \( x \**[)]** by multiplying both sides of the equation by 4


**Method B (soft weights)** (7 rejected of 120):

> Let's denote the total number of students at the grade level as \(**[ x]** \). ⏎  ⏎ According to the problem, three-fourths of the students have a desktop computer**[ at]** home. This means that**[ one]**-fourth of the students do not have a desktop computer**[ at]** home.**[  ⏎  ⏎ ]**We are**[ given]** that 20 students do not have desktop computers. Therefore, we can set up the following equation: ⏎  ⏎ \[ ⏎ \frac{1}{4} x = 20 ⏎ \] ⏎  ⏎ To find \( x \), we need to solve for \( x \**[)]** by multiplying both sides of the equation by 4
