from common import doc, F

doc("FIN-PUB-01", "Finance", "Public", "Supplier Payment Terms", "Accounts Payable",
 ("Terms", "Standard supplier payment terms are 38 days from receipt of a valid invoice. Suppliers who offer an early-payment discount of 1.6% are paid within 12 days."),
 ("Payment runs", "Payments are released on Tuesdays and Fridays only. A payment falling on a bank holiday is released on the next working day."),
 [F("38 days", "What are the standard supplier payment terms?", "38 days from receipt of a valid invoice.",
    "Supplier payment ke standard terms kitne din ke hain?",
    "As a vendor, how long will it take to get paid after you receive our invoice?"),
  F("Tuesdays and Fridays", "On which days of the week are supplier payments made?", "Tuesdays and Fridays.",
    "Supplier payments hafte ke kin dino me hoti hain?",
    "Which days does the payment run go out for vendors?")])

doc("FIN-PUB-02", "Finance", "Public", "Supplier Invoice Submission Guide", "Accounts Payable",
 ("Channel", "Suppliers submit invoices through the vendor portal; emailed invoices are not processed."),
 ("Required details", "Every invoice must quote the purchase order number in the format PO-IN-####-26 and the supplier's 15-character GSTIN. Invoices without a valid purchase order number are returned within 6 working days."),
 [F("emailed invoices are not processed", "Does the company process invoices sent by email?", "No, only invoices submitted through the vendor portal are processed.",
    "Kya email se bheje gaye invoices process hote hain?",
    "Can I just email my invoice to accounts, or do I have to go through the portal?"),
  F("PO-IN-####-26", "What format must the purchase order number on an invoice follow?", "PO-IN-####-26.",
    "Invoice par purchase order number kis format me likhna hota hai?",
    "What's the right format for the PO number on an invoice?")])

doc("FIN-PUB-03", "Finance", "Public", "Vendor Code of Conduct", "Procurement",
 ("Gifts", "Vendors must declare any gift to an employee valued above ₹2,850. Vendors found offering inducements are suspended for 24 months."),
 ("Conflicts", "Vendors must report conflicts of interest through the ethics line within 7 days of discovering them."),
 [F("₹2,850", "Above what value must a vendor declare a gift to an employee?", "Above ₹2,850.",
    "Employee ko diye gaye gift ko vendor ko kis value se upar declare karna padta hai?",
    "We want to send a small gift to someone on your team. At what value do we need to disclose it?"),
  F("suspended for 24 months", "How long is a vendor suspended for offering inducements?", "24 months.",
    "Inducement dene par vendor ko kitne mahine ke liye suspend kiya jata hai?",
    "What happens to a vendor caught offering bribes? How long is the ban?")])

doc("FIN-PUB-04", "Finance", "Public", "CSR and Sustainability Disclosure Summary", "Corporate Affairs",
 ("CSR commitment", "The company commits 2.3% of average net profit to CSR each year, concentrated on rural digital literacy and water conservation."),
 ("Reporting and volunteering", "The annual sustainability report is published by 30 September. Employee volunteering is capped at 16 paid hours per year."),
 [F("2.3% of average net profit", "What share of average net profit goes to CSR?", "2.3%.",
    "CSR par average net profit ka kitna percent kharch hota hai?",
    "For a school project: how much of its profit does the company put into CSR?"),
  F("16 paid hours", "How many paid volunteering hours does each employee get per year?", "16 paid hours.",
    "Employee volunteering ke liye saal me kitne paid ghante milte hain?",
    "I want to volunteer with the CSR team. How many working hours can I use per year?")])

doc("FIN-INT-01", "Finance", "Internal", "Petty Cash Management", "Finance Operations",
 ("Limits", "Petty cash payments are limited to ₹6,800 per transaction and ₹40,000 per office per month. Cash advances for travel are not permitted from petty cash."),
 ("Reconciliation", "Custodians reconcile the float every Friday and hand receipts to Finance the following Monday."),
 [F("₹6,800", "What is the per-transaction limit on petty cash payments?", "₹6,800.",
    "Petty cash payment ki per-transaction limit kitni hai?",
    "I need to buy a few supplies in cash. What's the most I can pay in one petty cash transaction?"),
  F("every Friday", "When do custodians reconcile the petty cash float?", "Every Friday.",
    "Petty cash float ka reconciliation kab hota hai?",
    "As the new custodian, when am I supposed to reconcile the cash float?")])

doc("FIN-INT-02", "Finance", "Internal", "Corporate Card Limits and Replacement", "Treasury",
 ("Limits", "The default corporate card limit is ₹1,25,000 per month. Personal use of the corporate card is a policy violation and is recovered through payroll."),
 ("Lost cards", "Lost cards must be blocked and reported within 2 hours. Replacement cards are issued in 4 business days."),
 [F("₹1,25,000", "What is the default corporate card monthly limit?", "₹1,25,000 per month.",
    "Corporate card ki default monthly limit kitni hai?",
    "I just received my corporate card. What's the monthly spending limit by default?"),
  F("within 2 hours", "How quickly must a lost corporate card be reported and blocked?", "Within 2 hours.",
    "Corporate card kho jaye to kitne ghante me block aur report karna hota hai?",
    "I think I lost my corporate card. How fast do I have to report it?")])

doc("FIN-INT-03", "Finance", "Internal", "GST Invoice Correction Window", "Tax Operations",
 ("Corrections", "Errors on outward GST invoices must be corrected through a credit note within 21 days of issue. Input credit reconciliation is completed by the 11th of every month."),
 ("Late corrections", "Corrections after that period need approval from the Tax Manager and may attract a late fee of ₹250 per day."),
 [F("within 21 days of issue", "Within what time must a GST invoice error be corrected using a credit note?", "Within 21 days of issue.",
    "GST invoice ki galti credit note se kitne din me sudharni hoti hai?",
    "We issued a GST invoice with the wrong amount. How long do we have to fix it with a credit note?"),
  F("₹250 per day", "What late fee can apply to late GST invoice corrections?", "₹250 per day.",
    "Late GST invoice correction par kitna per day late fee lag sakta hai?",
    "If we miss the correction window on an invoice, is there a daily penalty?")])

doc("FIN-INT-04", "Finance", "Internal", "Budget Reallocation Approvals", "Financial Planning",
 ("Authority", "Department heads may reallocate up to ₹5,50,000 between cost lines within a quarter. Larger reallocations need written approval from the Finance Business Partner."),
 ("Restrictions", "Reallocations out of the training budget are not permitted after the second quarter."),
 [F("₹5,50,000", "How much can a department head reallocate between cost lines in a quarter?", "Up to ₹5,50,000.",
    "Department head ek quarter me cost lines ke beech kitna budget reallocate kar sakta hai?",
    "I have savings in one cost line and need to move money to another. What's my authority limit?"),
  F("after the second quarter", "From when is reallocation out of the training budget not permitted?", "After the second quarter.",
    "Training budget se reallocation kab ke baad allowed nahi hai?",
    "It's quarter three and I want to shift training money elsewhere. Is that still allowed?")])

doc("FIN-CON-01", "Finance", "Confidential", "Capital Reserve and Treasury Investment Policy", "Treasury",
 ("Reserve", "The company maintains a capital reserve of at least 14% of annual revenue."),
 ("Investments", "Surplus cash may be invested only in instruments rated AA or above with maturity under 18 months. Exposure to any single issuer is capped at 9% of the portfolio."),
 [F("14% of annual revenue", "What minimum capital reserve must be maintained?", "At least 14% of annual revenue.",
    "Capital reserve kam se kam annual revenue ka kitna percent rakhna hota hai?",
    "What's the minimum amount of revenue we're required to hold in reserve?"),
  F("9% of the portfolio", "What is the cap on exposure to any single issuer?", "9% of the portfolio.",
    "Ek issuer me maximum exposure portfolio ka kitna percent ho sakta hai?",
    "How much of the treasury portfolio can sit with one issuer?")])

doc("FIN-CON-02", "Finance", "Confidential", "Acquisition Approval Thresholds", "Corporate Development",
 ("Thresholds", "Acquisitions above ₹12.5 crore require board approval. Those between ₹2.2 crore and ₹12.5 crore need the Investment Committee."),
 ("Diligence", "Due diligence must be completed within 64 days of the signed term sheet."),
 [F("₹12.5 crore", "Above what deal size is board approval required for an acquisition?", "Above ₹12.5 crore.",
    "Kitne bade acquisition ke liye board approval chahiye?",
    "We're looking at a possible acquisition. Above what value does it need board sign-off?"),
  F("within 64 days", "How long does the team have to complete due diligence after the signed term sheet?", "Within 64 days.",
    "Signed term sheet ke baad due diligence kitne din me poori karni hai?",
    "Term sheet's signed. How long does the team have to finish diligence?")])

doc("FIN-CON-03", "Finance", "Confidential", "Whistleblower Findings Handling", "Audit Committee Office",
 ("Timeline", "The Audit Committee closes whistleblower investigations within 75 days of the complaint. Complainant identity is protected for 5 years after closure."),
 ("Senior management", "Findings involving senior management are reviewed by an independent external counsel."),
 [F("within 75 days of the complaint", "Within what time must whistleblower investigations be closed?", "Within 75 days of the complaint.",
    "Whistleblower investigation kitne din me band honi chahiye?",
    "How long should a whistleblower complaint take to be resolved?"),
  F("independent external counsel", "Who reviews findings involving senior management?", "An independent external counsel.",
    "Senior management se jude findings ka review kaun karta hai?",
    "If a whistleblower complaint is about a senior leader, who looks into it?")])

doc("FIN-CON-04", "Finance", "Confidential", "Executive Compensation Disclosure Guidelines", "Board Secretariat",
 ("Disclosure", "Total annual compensation for the CEO is disclosed in the annual report and was set at ₹3.8 crore for the current year. Compensation reviews occur in the first week of May."),
 ("Variable pay", "Performance-linked pay for executive directors is capped at 70% of fixed pay."),
 [F("₹3.8 crore", "What is the CEO's total annual compensation this year?", "₹3.8 crore.",
    "Is saal CEO ki total annual compensation kitni hai?",
    "Do we know what the CEO's total pay package is this year?"),
  F("capped at 70%", "What cap applies to performance-linked pay for executive directors?", "70% of fixed pay.",
    "Executive directors ke performance-linked pay ki cap kitni hai?",
    "Is there a ceiling on variable pay for executive directors?")])
