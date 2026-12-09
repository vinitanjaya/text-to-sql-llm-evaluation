# Text-to-SQL LLM Evaluation

An end-to-end evaluation of two small open-source LLMs (3B parameters) that turn English questions into SQL, run on a free Kaggle T4 GPU.

I built a verified test set of 40 questions over the Chinook SQLite database, measured **execution accuracy**, analysed every failure by error type, and tested two low-cost improvements: a richer prompt and one self-correction retry.

![Execution accuracy by model and setup](images/text-to-sql-accuracy.png)

## Key results

| Model                     | v1 (baseline prompt) | v2 (prompt + relationships) | v2 + retry    |
| ------------------------- | -------------------- | --------------------------- | ------------- |
| Qwen2.5-Coder-3B-Instruct | **90.0%** (36/40)    | 90.0% (36/40)               | 90.0% (36/40) |
| Llama-3.2-3B-Instruct     | **70.0%** (28/40)    | 62.5% (25/40)               | 65.0% (26/40) |

1. **The code-specialised model is much stronger.** With the same prompt, Qwen2.5-Coder beats Llama 3.2 by 20 points. All of Qwen's failures are in the aggregation and hard levels.
2. **A prompt change must be tested per model.** The richer prompt (v2) did not change Qwen's overall accuracy (it fixed Q31 but broke Q35), and it lowered Llama's, including two simple questions it had answered correctly before.
3. **A query that runs is not always correct.** The retry turned 4 of Llama's 7 failing queries into runnable SQL, but only 1 of them became correct. An error message reveals schema or syntax problems, not wrong logic.
4. **The most common failure is a column taken from the wrong table, or one that does not exist.**

## How it works

1. **Database**: Chinook (a sample music store: artists, albums, tracks, customers, invoices, employees), built locally from the SQL script in [lerocha/chinook-database](https://github.com/lerocha/chinook-database).
2. **Test set**: 40 questions in four levels, each with a manually verified gold SQL query.

   | Level       | Questions | Example                                                                                                           |
   | ----------- | --------- | ----------------------------------------------------------------------------------------------------------------- |
   | simple      | 10        | How many customers are there?                                                                                     |
   | join        | 15        | List each album title with its artist name.                                                                       |
   | aggregation | 10        | What is the total sales per billing country, highest first?                                                       |
   | hard        | 5         | List the first and last names of customers whose total spending is above the average total spending per customer. |

3. **Generation**: each model gets the full database schema and one question, and must return only SQL. Greedy decoding (`do_sample=False`) makes the results reproducible. Both models run in fp16 on a T4 GPU.
4. **Evaluation (execution accuracy)**: the generated query and the gold query are both run on the database, and their result rows are compared. Row order and column names are ignored, and decimals are rounded to 2 places. Each answer is `correct`, `wrong` (runs but returns a different result) or `error` (fails to run).
5. **Safety**: the database is opened read-only, and only `SELECT` / `WITH` queries are executed.

## Verifying the gold SQL

A gold query is only useful if it is right. I checked every gold result against the raw tables, and two gold queries were corrected because they did not match the wording of the question:

- **Q22** ("List each employee's first and last name with their manager's..."): changed `INNER JOIN` to `LEFT JOIN`, so the general manager, who has no manager, is included.
- **Q35** ("Which customer has spent the most in total?"): removed an extra `TotalSpent` column that the question does not ask for.

Both were found because a model answer looked correct but was marked wrong, which is a reminder that evaluation data needs checking too.

## Error analysis

Every failed question got one primary error type. The same labels were used for both models.

| Error type              | Meaning                                          | Qwen  | Llama  |
| ----------------------- | ------------------------------------------------ | ----- | ------ |
| `hallucinated_column`   | column does not exist in the referenced table    | 2     | 5      |
| `missing_group_by`      | not grouped as the question asks ("per X")       | 0     | 2      |
| `wrong_table_or_column` | column exists, but is taken from the wrong table | 1     | 1      |
| `wrong_aggregation`     | the aggregation computes the wrong thing         | 1     | 0      |
| `wrong_join_type`       | `INNER JOIN` used where `LEFT JOIN` is needed    | 0     | 1      |
| `extra_join`            | an unnecessary join changes the result           | 0     | 1      |
| `missing_column`        | a requested column is not selected               | 0     | 1      |
| `reasoning_subquery`    | multi-step logic or comparison is wrong          | 0     | 1      |
| **Total failures**      |                                                  | **4** | **12** |

Example of a subtle failure (Llama, Q36): the question asks for customers whose **total** spending is above the average total per customer. Llama compared each customer's **average invoice** with the average invoice overall. The SQL runs and returns 23 customers instead of 22, so it looks almost right but answers a different question.

## Improvement experiments

Based on the error analysis, two general improvements were tested. The v1 results were kept unchanged, and every run was saved to its own file.

- **v2**: the prompt also lists the foreign-key relationships between tables and a few general rules (use only existing columns, join through the relationships, group by X for "per X", return only the requested columns).
- **v2 + retry**: if the v2 query fails to run, the SQLite error message is sent back to the model, which gets one chance to correct the query. A query that runs but is wrong is never retried, because the gold answer is not used during generation.

| Model | Setup      | Accuracy | Errors | Simple | Join  | Aggregation | Hard |
| ----- | ---------- | -------- | ------ | ------ | ----- | ----------- | ---- |
| Qwen  | v1         | 90.0%    | 2      | 10/10  | 15/15 | 8/10        | 3/5  |
| Qwen  | v2         | 90.0%    | 1      | 10/10  | 15/15 | 8/10        | 3/5  |
| Qwen  | v2 + retry | 90.0%    | 1      | 10/10  | 15/15 | 8/10        | 3/5  |
| Llama | v1         | 70.0%    | 5      | 9/10   | 13/15 | 3/10        | 3/5  |
| Llama | v2         | 62.5%    | 7      | 7/10   | 14/15 | 3/10        | 1/5  |
| Llama | v2 + retry | 65.0%    | 3      | 7/10   | 14/15 | 3/10        | 2/5  |

## Limitations

- **Small test set**: 40 questions on one database, so one question equals 2.5 points. Differences of 1 to 3 questions (for example Llama v1 vs v2) may be noise. The 20-point gap between the two models is more reliable.
- **Prompt v2 was designed after seeing the errors** on the same 40 questions, so it was not tested on unseen questions.
- **Execution accuracy is binary**, with no partial credit. A query with the right numbers but the wrong label column counts as wrong.

## How to run

The notebook was run on Kaggle with a T4 GPU.

1. Import `notebooks/text-to-sql-llm-evaluation.ipynb` into a Kaggle notebook.
2. In **Session options**, set **Accelerator** to **GPU T4** and turn **Internet** on.
3. Llama 3.2 is a gated model: request access on its [Hugging Face page](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), create a **Read** access token, and add it in Kaggle under **Add-ons → Secrets** with the label `HF_TOKEN`.
4. Run all cells.

To run elsewhere, install the packages in `requirements.txt` and replace the Kaggle Secrets login with your own way of providing the Hugging Face token. Never put the token in the notebook.

## Models and data

- [Qwen/Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct)
- [meta-llama/Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct), used under the Llama 3.2 Community License
- [Chinook database](https://github.com/lerocha/chinook-database) by Luis Rocha

Each model and the dataset are subject to their own licenses.
