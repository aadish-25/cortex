from common import doc, F

doc("ENG-PUB-01", "Engineering", "Public", "Responsible Vulnerability Disclosure Policy", "Security Engineering",
 ("Scope", "This policy invites external researchers to report security weaknesses in the company's public web properties and mobile apps. Testing that disrupts service, touches customer data, or involves social engineering of staff is out of scope."),
 ("Handling and rewards", "The security desk acknowledges every report on receipt and shares a triage verdict within 11 business days. Rewards follow severity: a critical finding earns ₹1,85,000, a high finding ₹62,500, and a medium finding ₹14,750. Duplicate reports receive no reward, and researchers are credited in the public hall of fame unless they ask to stay anonymous."),
 [F("11 business days", "After an outside researcher reports a bug, when do they get the triage decision?", "Within 11 business days.",
    "Researcher ne bug report kiya, to triage ka decision kitne din me milta hai?",
    "Hey, I submitted a vulnerability to your security team last week and haven't heard back on the verdict yet. What's the usual wait for the triage decision?"),
  F("₹1,85,000", "What is the reward for a critical vulnerability found by an outside researcher?", "₹1,85,000.",
    "Outside researcher ko critical vulnerability pe kitna reward milta hai?",
    "We have a researcher who says they found something severe in the mobile app. What would the payout be if it's rated critical?")])

doc("ENG-PUB-02", "Engineering", "Public", "Open Source Contribution Guidelines", "Open Source Program Office",
 ("Contributing", "Employees may contribute to approved open-source projects during working hours. Contributions to any project outside the approved list need prior sign-off from the Program Office. Every first-time contributor signs form CLA-OS-26 before a pull request is raised."),
 ("Maintainer duties", "Maintainers of company-owned public repositories reply to external pull requests within 9 calendar days. Issues that stay silent for 100 days are closed with a polite note and can be reopened by the reporter."),
 [F("CLA-OS-26", "Which form must a first-time open-source contributor sign before raising a pull request?", "Form CLA-OS-26.",
    "Open-source me pehli baar PR daalne se pehle kaunsa form sign karna padta hai?",
    "I want to send my first patch to one of our public repos. Is there some paperwork I have to complete before opening the PR?"),
  F("9 calendar days", "How long do maintainers of company public repos have to reply to an outside pull request?", "Within 9 calendar days.",
    "Company ke public repo pe external PR ka reply kitne din me dena hota hai?",
    "Someone from outside opened a PR on our public repo and it's just sitting there. How quickly are we supposed to respond?")])

doc("ENG-PUB-03", "Engineering", "Public", "Public API Versioning and Deprecation Policy", "API Platform Team",
 ("Support windows", "Every public API version is supported for at least 24 months after its successor launches. Breaking changes ship only in a new major version. Before an endpoint is retired the platform team publishes a deprecation notice at least 270 days in advance and emails all registered key holders."),
 ("Sandbox", "Sandbox keys are rotated every 33 days and old keys stop working immediately after rotation. Production keys are never rotated automatically."),
 [F("270 days", "How much notice must be given before a public API endpoint is retired?", "At least 270 days.",
    "Public API endpoint band karne se pehle kitne din ka notice dena padta hai?",
    "A partner is asking how far in advance they'll be warned if we sunset one of our public API endpoints. What's our commitment?"),
  F("every 33 days", "How often are sandbox API keys rotated?", "Every 33 days.",
    "Sandbox API keys kitne din me rotate hoti hain?",
    "My sandbox key suddenly stopped working. Is there a regular rotation schedule for those keys?")])

doc("ENG-PUB-04", "Engineering", "Public", "Developer Meetup and Hackathon Hosting Guidelines", "Developer Relations",
 ("Prizes and venues", "Public hackathons hosted by the company may offer a total prize pool of up to ₹3,40,000. Venues must seat at least 40 participants and normally no more than 150 unless Developer Relations approves an exception."),
 ("Ownership", "Participants retain ownership of their submissions. The company receives a non-exclusive licence to showcase them in talks and on its developer blog."),
 [F("₹3,40,000", "What is the maximum prize pool for a public hackathon the company hosts?", "Up to ₹3,40,000.",
    "Company ke public hackathon ka maximum prize pool kitna ho sakta hai?",
    "We're planning a community hackathon next quarter. How big can the total prize money be?"),
  F("non-exclusive licence", "What rights does the company get over hackathon submissions?", "A non-exclusive licence to showcase them.",
    "Hackathon submissions pe company ko kaunse rights milte hain?",
    "If someone wins our hackathon, do we end up owning their project or just have permission to show it off?")])

doc("ENG-INT-01", "Engineering", "Internal", "On-Call Rotation and Allowance", "Site Reliability Engineering",
 ("Allowance", "Engineers on the primary on-call rota receive a weekly allowance of ₹4,175, and secondary on-call engineers receive ₹2,090. No engineer may serve more than 2 consecutive weeks on primary."),
 ("Escalation", "A page that is not acknowledged for 7 minutes escalates automatically to the secondary engineer. Any call-out between midnight and 6 am earns a compensatory half day."),
 [F("₹4,175", "How much is the weekly allowance for primary on-call?", "₹4,175 per week.",
    "Primary on-call ka weekly allowance kitna hai?",
    "I'm about to join the on-call rota. What's the weekly allowance for being primary?"),
  F("7 minutes", "After how long does an unacknowledged page escalate to the secondary engineer?", "After 7 minutes.",
    "Page acknowledge na ho to secondary ke paas kitne minute me escalate hota hai?",
    "If I miss a page while I'm away from my laptop, how long before it bounces to the backup person?")])

doc("ENG-INT-02", "Engineering", "Internal", "Code Review and Merge SLA", "Engineering Productivity",
 ("Review targets", "Every pull request receives a first review within 6 working hours of being marked ready. Pull requests above 800 changed lines require two approving reviewers."),
 ("Special cases", "Anything touching the payments module needs a reviewer from the payments guild. Branches inactive for 21 days are archived automatically and can be restored on request."),
 [F("6 working hours", "What is the target time for a first review on a pull request?", "Within 6 working hours of being marked ready.",
    "Pull request ka first review kitne ghante me hona chahiye?",
    "I raised a PR this morning and nobody has looked at it. What turnaround should I expect for the first review?"),
  F("800 changed lines", "When does a pull request need two reviewers?", "When it exceeds 800 changed lines.",
    "Kitni lines badalne par PR ko do reviewers chahiye hote hain?",
    "My PR is pretty big. At what size does it need a second approver?")])

doc("ENG-INT-03", "Engineering", "Internal", "Staging Environment Cost Control", "Platform Engineering",
 ("Budget cap", "Each product team has a staging budget cap of ₹62,000 per month. Teams exceeding the cap for two months running must present a cost review to the Platform Council."),
 ("Idle shutdown", "Environments idle for 11 consecutive hours are shut down automatically and restored on request within 15 minutes."),
 [F("₹62,000", "What is the monthly staging budget cap per product team?", "₹62,000 per month.",
    "Har product team ka monthly staging budget cap kitna hai?",
    "Our staging bill looks high. What's the monthly ceiling we're allowed per team?"),
  F("11 consecutive hours", "When are idle staging environments automatically shut down?", "After 11 consecutive idle hours.",
    "Staging environment kitni der idle rehne par apne aap band ho jata hai?",
    "My staging box vanished overnight. Is there a rule that shuts idle environments down?")])

doc("ENG-INT-04", "Engineering", "Internal", "Third-Party Library License Review", "Engineering Governance",
 ("Allowed licences", "Libraries under MIT, BSD, and Apache-2.0 licences may be adopted without review. Dependencies without a declared licence are blocked in CI."),
 ("AGPL requests", "Any library under AGPL requires a request on form LIC-REQ-318. Legal returns a decision within 4 working days."),
 [F("LIC-REQ-318", "Which form is needed to request approval to use an AGPL library?", "Form LIC-REQ-318.",
    "AGPL library use karne ki approval ke liye kaunsa form bharna hota hai?",
    "I'd like to pull in a library that's AGPL licensed. Is there a form I should file first?"),
  F("4 working days", "How long does Legal take to decide on an AGPL library request?", "Within 4 working days.",
    "AGPL library request par Legal kitne din me decision deta hai?",
    "I filed the paperwork for an AGPL dependency. How long should I wait for Legal to respond?")])

doc("ENG-CON-01", "Engineering", "Confidential", "Production Database Break-Glass Access", "Database Reliability",
 ("Grants", "Break-glass credentials grant temporary write access to production databases during declared incidents. Each grant requires approval from two on-call leads and expires automatically after 90 minutes."),
 ("Audit", "All break-glass sessions are recorded and the recordings are retained for 400 days. Any use outside a declared incident is escalated to the CISO."),
 [F("90 minutes", "How long does a break-glass production database grant last?", "90 minutes, then it expires automatically.",
    "Break-glass production database access kitni der baad apne aap expire hota hai?",
    "During an incident I may need emergency write access to the prod database. How long would that stay active?"),
  F("400 days", "How long are break-glass session recordings retained?", "400 days.",
    "Break-glass session recordings kitne din tak rakhi jati hain?",
    "Auditors are asking how long we keep recordings of emergency database sessions. What's our retention?")])

doc("ENG-CON-02", "Engineering", "Confidential", "Critical Incident Escalation Protocol", "Incident Command",
 ("Declaring P0", "A P0 incident is declared when 6.5% or more of payment transactions fail for 5 consecutive minutes. Customer communications are cleared by the Head of Support."),
 ("Response", "The incident commander must open the bridge call within 12 minutes of declaration. Post-incident reviews are published within 6 business days."),
 [F("6.5%", "At what payment failure rate is a P0 incident declared?", "When 6.5% or more of payment transactions fail for 5 consecutive minutes.",
    "Payment failure rate kitna ho to P0 incident declare hota hai?",
    "Payments look shaky right now. At what failure percentage do we officially call it a P0?"),
  F("within 12 minutes", "How quickly must the incident commander open the bridge call after a P0 is declared?", "Within 12 minutes.",
    "P0 declare hone ke baad bridge call kitne minute me shuru karni hoti hai?",
    "We just declared a P0. How long does the commander have to get everyone on the bridge?")])

doc("ENG-CON-03", "Engineering", "Confidential", "Source Code Escrow and Due Diligence Handling", "Legal Engineering",
 ("Escrow", "The company deposits source code for its flagship platform with an escrow agent every 45 days."),
 ("Due diligence", "During acquisition due diligence, external reviewers may inspect code only inside a monitored virtual data room, and downloads are disabled. Each bidder is limited to 6 named reviewers."),
 [F("every 45 days", "How often is flagship platform source code deposited with the escrow agent?", "Every 45 days.",
    "Flagship platform ka source code escrow agent ke paas kitne din me jama hota hai?",
    "A client asked how fresh our escrowed source code is. How often do we update the deposit?"),
  F("6 named reviewers", "How many reviewers can each bidder have in the due diligence data room?", "6 named reviewers.",
    "Due diligence data room me har bidder ke kitne reviewers allowed hain?",
    "A bidder wants to send their whole team into the data room. What's the cap on reviewers?")])

doc("ENG-CON-04", "Engineering", "Confidential", "Penetration Test Remediation Register", "Security Assurance",
 ("Deadlines", "Critical findings from external penetration tests must be remediated within 9 days of the report, and high findings within 30 days. Retests are scheduled within 14 days of a claimed fix."),
 ("Risk acceptance", "Risk acceptance for a critical finding requires written approval from the CISO and is valid for 60 days, after which the finding must be fixed or re-approved."),
 [F("within 9 days of the report", "What is the remediation deadline for critical penetration test findings?", "Within 9 days of the report.",
    "Pen test ke critical findings ko kitne din me fix karna zaroori hai?",
    "The latest pen test flagged a critical issue. How many days do we have to fix it?"),
  F("valid for 60 days", "How long is risk acceptance valid for a critical finding?", "60 days, with the CISO's written approval.",
    "Critical finding ke risk acceptance ki validity kitni hoti hai?",
    "If we can't fix a critical finding in time, how long does the CISO's risk acceptance last?")])
