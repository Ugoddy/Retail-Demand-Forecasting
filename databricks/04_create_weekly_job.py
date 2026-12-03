# Databricks notebook source
# MAGIC %md
# MAGIC # Retail Demand Forecasting — Databricks 4: Schedule the weekly forecast job
# MAGIC
# MAGIC Creates (or updates) a Databricks Job that runs `03_batch_forecast` every Monday at 07:00 UK time on serverless compute.

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks.sdk.service import jobs

w = WorkspaceClient()
here = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
target = here.rsplit("/", 1)[0] + "/03_batch_forecast"
JOB_NAME = "retail-demand-weekly-forecast"

settings = dict(
    name=JOB_NAME,
    tasks=[jobs.Task(task_key="batch_forecast",
                     notebook_task=jobs.NotebookTask(notebook_path=target, source=jobs.Source.WORKSPACE))],
    schedule=jobs.CronSchedule(quartz_cron_expression="0 0 7 ? * MON", timezone_id="Europe/London",
                               pause_status=jobs.PauseStatus.UNPAUSED),
    max_concurrent_runs=1,
    tags={"project": "retail-demand-forecasting"},
)
existing = [j for j in w.jobs.list(name=JOB_NAME)]
if existing:
    job_id = existing[0].job_id
    w.jobs.reset(job_id=job_id, new_settings=jobs.JobSettings(**settings))
    print(f"Updated job {JOB_NAME} ({job_id})")
else:
    job_id = w.jobs.create(**settings).job_id
    print(f"Created job {JOB_NAME} ({job_id})")
print("Runs:", target, "| every Monday 07:00 Europe/London")
