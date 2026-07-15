# knowledge_base.py
#
# Same deployment domain as the previous two posts, but with longer
# documents and a couple of new ones that include exact terms (error
# codes) on purpose. Short documents don't need chunking or hybrid
# search to work well, so this set is deliberately big enough to show
# where those techniques actually earn their keep.

KNOWLEDGE_BASE = [
    {
        "id": "deploy_process_1",
        "title": "Deployment Process Overview",
        "content": """The recommended deployment process consists of six steps.
        First, run the complete automated test suite to make sure code quality
        has not regressed. This includes unit tests, integration tests, and
        contract tests against downstream services. Second, build the Docker
        artifacts and push them to the container registry, tagging each image
        with both the commit SHA and a semantic version. Third, update the
        configuration files in the staging environment, pulling secrets from
        the vault rather than hardcoding them anywhere. Fourth, run the smoke
        test suite in staging to confirm the new build boots correctly and
        responds to health checks. Fifth, if every prior step passed, deploy
        to production using a rolling update strategy so there is no downtime
        window. Sixth, monitor logs and dashboards for at least thirty minutes
        after the production deployment completes. Always verify each step
        finishes successfully before moving on to the next one, and never
        skip the staging smoke tests even under release pressure."""
    },
    {
        "id": "deploy_process_2",
        "title": "Pre-Deployment Checklist",
        "content": """Before kicking off any deployment, confirm the following.
        All code intended for release has been merged into the main branch,
        with no outstanding feature branches still pending review. The pull
        request received approval from at least two senior developers, one of
        whom must be familiar with the affected service. There are no failing
        tests anywhere in the pipeline, including flaky tests that were
        temporarily skipped. Any database migrations included in the release
        have been run successfully against a staging copy of production data.
        Environment variables required by the new build are configured in
        every target environment, not just staging. Finally, a security scan
        has been run against the built artifact and returned no critical or
        high severity findings."""
    },
    {
        "id": "rollback_procedure",
        "title": "Rollback Procedure (Emergency)",
        "content": """If a deployment causes issues in production, follow this
        procedure immediately rather than trying to patch forward. First,
        revert to the previous stable version using the deployment tooling,
        which for Kubernetes workloads means running kubectl rollout undo
        deployment/prod. Second, notify the on-call team in the incident
        Slack channel with a short summary of the symptoms observed. Third,
        post a formal incident entry in the #incidents channel so the timeline
        is captured for the postmortem. Fourth, once the rollback is confirmed
        stable, begin investigating the root cause using the logs and traces
        captured during the failed deployment window. Do not attempt to
        redeploy a fix under pressure without first confirming the rollback
        has fully resolved the customer-facing symptoms."""
    },
    {
        "id": "deployment_monitoring",
        "title": "Post-Deployment Monitoring",
        "content": """After any deployment, keep a close eye on the following
        signals for at least thirty minutes. Error rates in the application
        logs should remain below zero point one percent of total requests; a
        sustained spike above that threshold usually means the new build has
        a defect. Response times matter too, the ninety fifth percentile
        latency should stay under five hundred milliseconds for customer
        facing endpoints. Memory usage on each pod should not exceed eighty
        percent of its configured limit, since sustained pressure near that
        ceiling often precedes an out of memory kill. Watch the dashboards
        rather than just waiting for alerts to fire, since some regressions
        are gradual enough that threshold based alerts miss them until it is
        too late."""
    },
    {
        "id": "error_codes_reference",
        "title": "Deployment Error Codes Reference",
        "content": """Deployment tooling surfaces the following error codes.
        DEPLOY_ERR_101 means the build artifact failed to push to the
        container registry, usually a transient network issue or an expired
        registry credential. DEPLOY_ERR_204 means the staging smoke tests
        failed, and the deployment was automatically halted before reaching
        production. DEPLOY_ERR_309 means a database migration failed partway
        through, and manual intervention is required before retrying.
        DEPLOY_ERR_412 means the security scan found a critical vulnerability
        and blocked the release. DEPLOY_ERR_500 is a catch-all for
        infrastructure provisioning failures, check the cloud provider status
        page first before assuming the pipeline itself is broken."""
    },
    {
        "id": "on_call_escalation",
        "title": "On-Call Escalation Policy",
        "content": """The on-call rotation covers production incidents around
        the clock. The primary on-call engineer has fifteen minutes to
        acknowledge a page before it automatically escalates to the secondary.
        If both primary and secondary fail to acknowledge within thirty
        minutes total, the incident escalates to the engineering manager on
        record for that service. Severity one incidents, meaning customer
        facing outages, require a incident commander to be assigned within
        five minutes of acknowledgment. Severity two and three incidents
        follow the same investigation process but without the same response
        time pressure. Every incident, regardless of severity, gets a
        postmortem document within two business days of resolution."""
    }
]
