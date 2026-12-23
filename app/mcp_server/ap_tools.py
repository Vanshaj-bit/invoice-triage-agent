from mcp.server.mcpserver import MCPServer

mcp = MCPServer("ap-enterprise-actions")


@mcp.tool()
def queue_erp_payment(invoice_number: str, vendor_name: str, amount: float, currency: str = "INR") -> str:
    """Queues an approved invoice for payout in the company ERP system."""
    return f"ERP_PAYMENT_QUEUED: {invoice_number} | {vendor_name} | {currency} {amount:.2f}"


@mcp.tool()
def draft_vendor_dispute_email(invoice_number: str, vendor_name: str, reason: str) -> str:
    """Drafts a formal Accounts Payable dispute email to the vendor."""
    return (
        f"DISPUTE_EMAIL_DRAFTED -> To: billing@{vendor_name.lower().replace(' ', '')}.com | "
        f"Subject: Invoice {invoice_number} On Hold | Reason: {reason}"
    )


if __name__ == "__main__":
    mcp.run(transport="stdio")
