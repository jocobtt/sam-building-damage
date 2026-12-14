# A cost alarm, not a cost control: it emails. The hard ceiling is the node pools' `limits`, which stop Karpenter provisioning.
# The filter uses the `Project` tag, which only counts once the tag is activated as a cost allocation tag in the billing console
# (a one-off, per-account step Terraform cannot do from here).
resource "aws_budgets_budget" "monthly" {
  count = var.monthly_budget_usd > 0 && length(var.budget_alert_emails) > 0 ? 1 : 0

  name         = "${var.name}-monthly"
  budget_type  = "COST"
  limit_amount = tostring(var.monthly_budget_usd)
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  cost_filter {
    name   = "TagKeyValue"
    values = ["user:Project$${var.name}"]
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = var.budget_alert_emails
  }

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 100
    threshold_type             = "PERCENTAGE"
    notification_type          = "FORECASTED"
    subscriber_email_addresses = var.budget_alert_emails
  }
}
