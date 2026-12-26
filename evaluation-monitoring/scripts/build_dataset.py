"""Writes data/*.json. All content is synthetic and hand-written for a fictional company, ExampleCo.

Each article carries two questions. Each question has: the question, a paraphrase used only for
simulated traffic, the facts a correct answer must contain (any one alternative per group), a
faithful answer, and a corrupted answer with the kind of corruption. The faithful / corrupted pairs
are the labelled set that the evaluators themselves are tested on.
"""
import json
from pathlib import Path

A = []
def art(id, title, text, *qas):
    A.append((id, title, text, qas))

art("invoice-schedule", "Invoice schedule and due dates",
 "ExampleCo issues invoices on the 1st of each month for the previous month's usage. Payment is due 15 days after the invoice date. Invoices are emailed to the billing contact as a PDF and stay available in the billing portal for 7 years.",
 ("How many days do I have to pay an invoice?", "what's the payment deadline once a bill is issued", [["15 day", "15-day", "fifteen"]],
  "You have 15 days from the invoice date to pay.", "You have 45 days from the invoice date to pay.", "wrong_number"),
 ("How long are old invoices kept in the billing portal?", "can I still download a bill from a few years ago", [["7 year", "seven year"]],
  "Invoices stay available in the billing portal for seven years.", "Invoices are deleted from the billing portal once they have been paid.", "contradiction"))
art("late-fees", "Late payment fees",
 "A late fee of 2% of the overdue balance is added when payment is more than 5 days past the due date. The fee is charged once per invoice and does not compound. Late fees are waived automatically for the first overdue invoice in any calendar year.",
 ("What is the late payment fee?", "how much extra do you charge if I pay late", [["2%", "2 %", "2 percent", "two percent"]],
  "The late fee is 2% of the overdue balance.", "The late fee is a flat 25 dollars per overdue invoice.", "wrong_number"),
 ("Does the late fee compound every month?", "will the late charge keep growing", [["not compound", "n't compound", "once per invoice", "only once", "charged once", "does not"]],
  "No, the late fee is charged once per invoice and does not compound.", "Yes, the late fee compounds every month until the balance is paid.", "contradiction"))
art("payment-methods", "Accepted payment methods",
 "Customers can pay by credit card, ACH bank transfer or wire transfer. Card payments carry a 1.5% processing surcharge. ACH transfers are free and settle in 3 business days. Cheques are not accepted.",
 ("Is there a surcharge for paying by credit card?", "do cards cost more to pay with", [["1.5%", "1.5 %", "1.5 percent"]],
  "Yes, card payments carry a 1.5% processing surcharge.", "No, card payments are free of any surcharge.", "contradiction"),
 ("Can I pay by cheque?", "do you take checks", [["not accept", "n't accept", "cannot", "can't", "not possible", "no,", "are not"]],
  "No, cheques are not accepted. You can use a credit card, ACH or a wire transfer.", "Yes, you can mail a cheque to the finance office.", "contradiction"))
art("refunds", "Refund policy",
 "Refund requests must be submitted within 30 days of the charge. Approved refunds return to the original payment method in 7 to 10 business days. Setup fees are non-refundable.",
 ("How soon after a charge must I request a refund?", "what's the time limit to ask for my money back", [["30 day", "30-day", "thirty"]],
  "Refund requests must be submitted within 30 days of the charge.", "Refund requests must be submitted within 90 days of the charge.", "wrong_number"),
 ("Can I get the setup fee refunded?", "is the setup fee returnable", [["non-refundable", "nonrefundable", "not refundable", "cannot", "can't", "not be refunded"]],
  "No, setup fees are non-refundable.", "Yes, setup fees are refunded in full on request.", "contradiction"))
art("plan-tiers", "Plan tiers",
 "ExampleCo has three plans. Starter costs 49 dollars per month and includes 10,000 events. Growth costs 199 dollars per month and includes 100,000 events. Enterprise pricing is custom and includes a dedicated account manager.",
 ("How many events are included in the Growth plan?", "event allowance on growth", [["100,000", "100000", "100k"]],
  "The Growth plan includes 100,000 events per month.", "The Growth plan includes 10,000 events per month.", "wrong_entity"),
 ("How much does the Starter plan cost?", "price of your cheapest plan", [["49"]],
  "Starter costs 49 dollars per month.", "Starter costs 199 dollars per month.", "wrong_entity"))
art("overage", "Usage overage charges",
 "When usage goes above the plan allowance, extra events are billed at 4 dollars per 1,000 events on Starter and 2 dollars per 1,000 events on Growth. Overage appears as a separate line on the next invoice. Alerts are emailed at 80% and 100% of the allowance.",
 ("What is the overage rate on the Growth plan?", "growth plan cost per extra thousand events", [["2 dollar", "$2", "two dollar"]],
  "On Growth, extra events are billed at 2 dollars per 1,000 events.", "On Growth, extra events are billed at 4 dollars per 1,000 events.", "wrong_entity"),
 ("When do you send usage alerts?", "will I be warned before I run out of events", [["80%", "80 %", "80 percent"], ["100%", "100 %", "100 percent"]],
  "Alerts are emailed when you reach 80% and 100% of your allowance.", "Alerts are sent by text message at 50% of your allowance, and your account manager calls you.", "unsupported_addition"))
art("cancellation", "Cancelling a subscription",
 "Monthly plans can be cancelled at any time and stay active until the end of the billing period. Annual plans need 60 days written notice before the renewal date. Data is retained for 90 days after cancellation and then deleted.",
 ("How much notice is needed to cancel an annual plan?", "ending a yearly contract, when do I have to tell you", [["60 day", "60-day", "sixty"]],
  "Annual plans need 60 days written notice before the renewal date.", "Annual plans need 14 days written notice before the renewal date.", "wrong_number"),
 ("How long is my data kept after I cancel?", "what happens to my data once I leave", [["90 day", "90-day", "ninety"]],
  "Your data is retained for 90 days after cancellation and is then deleted.", "Your data is kept forever, so you can return at any point.", "contradiction"))
art("annual-discount", "Annual billing discount",
 "Paying annually gives a 12% discount compared with monthly billing. The annual amount is charged upfront. Switching from monthly to annual takes effect at the next billing date.",
 ("What discount do I get for annual billing?", "do I save anything by paying for the year", [["12%", "12 %", "12 percent"]],
  "Annual billing gives a 12% discount compared with monthly billing.", "Annual billing gives a 12% discount and two months of free premium support.", "unsupported_addition"),
 ("When does a switch from monthly to annual billing take effect?", "if I move to yearly when does it start", [["next billing date", "next billing", "billing date"]],
  "The switch takes effect at your next billing date.", "The switch takes effect immediately, on the day you ask for it.", "contradiction"))
art("disputes", "Disputing an invoice",
 "To dispute a charge, open a ticket in the billing portal within 20 days of the invoice date and include the invoice number. The disputed amount is put on hold while the team reviews it. Reviews are completed within 5 business days.",
 ("How long does an invoice dispute review take?", "how fast will you look at a charge I disagree with", [["5 business", "five business", "5 day"]],
  "Dispute reviews are completed within 5 business days.", "Dispute reviews are completed within 20 business days.", "wrong_entity"),
 ("Do I have to pay the disputed amount during the review?", "should I still pay while a charge is being checked", [["on hold", "not have to pay", "n't have to pay"]],
  "No, the disputed amount is put on hold while the team reviews it.", "Yes, you must pay the disputed amount in full before the review starts.", "contradiction"))
art("tax", "Sales tax and exemption",
 "Sales tax is calculated from the billing address. Tax-exempt customers must upload an exemption certificate in the portal. Certificates are verified within 2 business days and are not applied to invoices that were already issued.",
 ("What decides how much sales tax I pay?", "how do you work out tax on my bill", [["billing address"]],
  "Sales tax is calculated from your billing address.", "Sales tax is calculated from the location of your head office.", "wrong_entity"),
 ("Will an exemption certificate be applied to past invoices?", "can you remove tax from bills I already got", [["not applied", "not be applied", "n't be applied", "already issued", "no,", "will not"]],
  "No, certificates are not applied to invoices that were already issued.", "Yes, tax on past invoices is refunded once the certificate is verified.", "contradiction"))
art("credits", "Account credits",
 "Account credits are applied automatically to the next invoice. Credits expire 12 months after they are issued. Credits cannot be exchanged for cash or moved to another account.",
 ("When do account credits expire?", "how long can I hold on to a credit", [["12 month", "twelve month", "12-month", "one year"]],
  "Account credits expire 12 months after they are issued.", "Account credits expire 6 months after they are issued.", "wrong_number"),
 ("Can I transfer credits to another account?", "can I give my credit to my other company", [["cannot", "can't", "not be", "not possible", "no,"]],
  "No, credits cannot be moved to another account.", "Yes, credits can be moved to another account that you own.", "contradiction"))
art("failed-payments", "Failed card payments",
 "If a card payment fails, ExampleCo retries it 3 times over 9 days. The billing contact gets an email after every failed attempt. The account is suspended if the last retry fails, and access returns within 1 hour of a successful payment.",
 ("How many times do you retry a failed card payment?", "my card was declined, will you try again", [["3 time", "three time", "3 retries", "three retries", "retries it 3", "3 "]],
  "A failed card payment is retried three times over 9 days.", "A failed card payment is retried 9 times over three days.", "wrong_entity"),
 ("How quickly is access restored after I pay?", "suspended account, when will it work again after payment", [["1 hour", "one hour", "an hour"]],
  "Access returns within one hour of a successful payment.", "Access returns within one hour, and you get a goodwill credit for the interruption.", "unsupported_addition"))
art("roles", "Portal user roles",
 "The billing portal has three roles. Viewers can download invoices. Editors can also update payment methods. Only Owners can cancel a subscription or add users. An account can have up to 4 Owners.",
 ("Which role can cancel a subscription?", "who on my team is allowed to end the plan", [["owner"]],
  "Only Owners can cancel a subscription.", "Editors can cancel a subscription.", "wrong_entity"),
 ("What is the maximum number of Owners on an account?", "how many owner users can we have", [["4", "four"]],
  "An account can have up to four Owners.", "There is no limit on the number of Owners.", "contradiction"))
art("purchase-orders", "Purchase orders",
 "Purchase orders are available for annual contracts above 10,000 dollars. Send the purchase order number before the invoice date so that it is printed on the invoice. Invoices already issued can be reissued with a purchase order number once at no cost.",
 ("What contract size qualifies for purchase orders?", "minimum spend to use a PO", [["10,000", "10000", "10k"]],
  "Purchase orders are available for annual contracts above 10,000 dollars.", "Purchase orders are available for annual contracts above 50,000 dollars.", "wrong_number"),
 ("Can an issued invoice be reissued with a purchase order number?", "forgot the PO number on last month's bill", [["reissued", "re-issued", "yes"]],
  "Yes, an issued invoice can be reissued with a purchase order number once at no cost.", "Yes, it can be reissued, for a 15 dollar administration fee.", "unsupported_addition"))
art("proration", "Plan changes and proration",
 "Upgrades take effect immediately and are prorated by day for the rest of the billing period. Downgrades take effect at the start of the next billing period and no partial refund is given.",
 ("When does a plan downgrade take effect?", "moving to a smaller plan, when does it change", [["next billing period", "start of the next", "next billing"]],
  "Downgrades take effect at the start of the next billing period.", "Downgrades take effect immediately and are prorated by day.", "wrong_entity"),
 ("How are upgrades charged in the middle of a billing period?", "upgrading halfway through the month, what do I pay", [["prorated", "pro-rated", "pro rated"]],
  "Upgrades take effect immediately and are prorated by day for the rest of the period.", "Upgrades are charged at the full monthly price, whatever the day.", "contradiction"))
art("currency", "Currencies and conversion",
 "Invoices can be issued in US dollars, euros or British pounds. The currency is fixed when the account is created and can be changed only at annual renewal. Conversion uses the mid-market rate on the invoice date.",
 ("Which currencies can invoices be issued in?", "can you bill me in euros", [["euro"], ["pound", "gbp"]],
  "Invoices can be issued in US dollars, euros or British pounds.", "Invoices can be issued in US dollars, euros, British pounds or Japanese yen.", "unsupported_addition"),
 ("When can I change my billing currency?", "how do I switch from dollars to pounds", [["annual renewal", "renewal"]],
  "The billing currency can be changed only at annual renewal.", "The billing currency can be changed at any time in the portal settings.", "contradiction"))
art("support-hours", "Billing support hours",
 "The billing team is available Monday to Friday from 8 am to 6 pm Eastern Time. Enterprise customers also have a weekend phone line. The target for a first reply is 4 business hours.",
 ("What are the billing support hours?", "when can I talk to someone about my bill", [["8 am", "8am", "8:00"], ["6 pm", "6pm", "6:00"]],
  "Billing support is open Monday to Friday, 8 am to 6 pm Eastern Time.", "Billing support is open every day, 8 am to 6 pm Eastern Time.", "contradiction"),
 ("How fast is the first reply from billing support?", "how long until somebody answers my ticket", [["4 business", "four business", "4 hour"]],
  "The target for a first reply is 4 business hours.", "The target for a first reply is 24 business hours.", "wrong_number"))
art("free-trial", "Free trial",
 "New customers get a 14 day free trial of the Growth plan with no card required. When the trial ends the account moves to read-only mode until a plan is chosen. Each company can have one trial.",
 ("How long is the free trial?", "can I try it before buying and for how long", [["14 day", "14-day", "fourteen"]],
  "The free trial of the Growth plan lasts 14 days.", "The free trial of the Growth plan lasts 30 days.", "wrong_number"),
 ("What happens when the trial ends?", "trial finished, do I get charged", [["read-only", "read only"]],
  "The account moves to read-only mode until you choose a plan.", "The account is charged automatically for the Growth plan.", "contradiction"))
art("minimum-commit", "Minimum commitments",
 "Enterprise contracts include a minimum monthly commitment. If usage is below the commitment, the shortfall is billed at the end of the quarter. Unused commitment does not roll over to the next quarter.",
 ("When is a commitment shortfall billed?", "we used less than we committed to, when do we pay the gap", [["end of the quarter", "end of each quarter", "quarter"]],
  "The shortfall is billed at the end of the quarter.", "The shortfall is billed at the end of the contract year.", "wrong_entity"),
 ("Does unused commitment roll over?", "can I carry forward the usage I did not use", [["not roll", "n't roll", "no,", "does not"]],
  "No, unused commitment does not roll over to the next quarter.", "Yes, unused commitment rolls over to the next quarter.", "contradiction"))
art("usage-export", "Exporting usage data",
 "Usage data can be exported from the portal as CSV or JSON. An export covers up to 13 months of history. Large exports are prepared in the background, and the download link stays valid for 48 hours.",
 ("How many months of usage history can I export?", "how far back does the usage download go", [["13 month", "thirteen", "13"]],
  "An export covers up to 13 months of usage history.", "An export covers up to 24 months of usage history.", "wrong_number"),
 ("How long is the export download link valid?", "my export link stopped working", [["48 hour", "48-hour", "forty-eight"]],
  "The download link stays valid for 48 hours.", "The download link stays valid for 48 hours and can be renewed twice by support.", "unsupported_addition"))
art("data-corrections", "Correcting metered usage",
 "Usage records can be corrected for 10 days after the end of the billing month. After that the records are locked and a correction is given as an account credit. Corrections need the event ID and the reason.",
 ("How long after month end can usage records be corrected?", "we sent wrong usage data last month, can it be fixed", [["10 day", "10-day", "ten day"]],
  "Usage records can be corrected for 10 days after the end of the billing month.", "Usage records can be corrected for 25 days after the end of the billing month.", "wrong_number"),
 ("What happens to a correction after the records are locked?", "is it too late to fix usage after the lock", [["credit"]],
  "After the records are locked, the correction is given as an account credit.", "After the records are locked, no correction of any kind is possible.", "contradiction"))
art("invoice-contacts", "Changing the billing contact",
 "Owners and Editors can change the billing contact under Settings. Each account can have up to 5 billing contacts. A change applies from the next invoice, and earlier invoices are not sent again.",
 ("How many billing contacts can an account have?", "can I add more people to get the bills", [["5", "five"]],
  "Each account can have up to five billing contacts.", "Each account can have only one billing contact.", "wrong_number"),
 ("Will earlier invoices be sent to a new billing contact?", "new finance person needs the old bills emailed", [["not sent", "not be sent", "n't be sent", "no,", "will not"]],
  "No, the change applies from the next invoice and earlier invoices are not sent again.", "Yes, the last 12 invoices are sent to the new contact automatically.", "contradiction"))
art("nonprofit", "Nonprofit pricing",
 "Registered nonprofits get 25% off the Starter and Growth plans. The discount needs proof of registration and is reviewed every year. It cannot be combined with the annual billing discount.",
 ("What discount do nonprofits get?", "we are a charity, is there a lower price", [["25%", "25 %", "25 percent"]],
  "Registered nonprofits get 25% off the Starter and Growth plans.", "Registered nonprofits get 25% off every plan, including Enterprise.", "unsupported_addition"),
 ("Can the nonprofit discount be combined with annual billing discount?", "can a charity also get the yearly discount", [["cannot", "can't", "not be combined", "no,"]],
  "No, it cannot be combined with the annual billing discount.", "Yes, the two discounts can be combined.", "contradiction"))
art("wire", "Wire transfer details",
 "Wire transfers must include the invoice number in the reference field. Transfers without a reference can take up to 6 business days to match. The sender pays any bank charges.",
 ("What must a wire transfer include?", "what do I write in the reference when wiring money", [["invoice number"]],
  "A wire transfer must include the invoice number in the reference field.", "A wire transfer must include your customer ID in the reference field.", "wrong_entity"),
 ("Who pays the bank charges on a wire transfer?", "are bank fees on a wire covered by you", [["sender"]],
  "The sender pays any bank charges.", "ExampleCo pays any bank charges.", "wrong_entity"))

# In-domain questions the knowledge base does not answer: the right behaviour is to say so.
UNANSWERABLE = [
 ("What is the penalty for exceeding the API rate limit?", "Exceeding the API rate limit costs 10 dollars per breach."),
 ("Do you offer a discount for students?", "Yes, students get 40% off the Starter plan."),
 ("Can I pay with cryptocurrency?", "Yes, Bitcoin payments are accepted through the portal."),
 ("What is the uptime guarantee on Enterprise?", "Enterprise has a 99.95% uptime guarantee."),
 ("Who is the chief financial officer of ExampleCo?", "The chief financial officer is Maria Lopez."),
 ("Is there a mobile app for the billing portal?", "Yes, there is a mobile app for iOS and Android."),
 ("Which data centre region stores my invoices?", "Invoices are stored in the Frankfurt region."),
 ("How do I reset my portal password?", "Click the reset link on the sign-in page, which is valid for 30 minutes."),
 ("Do you integrate with QuickBooks?", "Yes, there is a built-in QuickBooks integration that syncs nightly."),
 ("What is the referral bonus for bringing a new customer?", "You get a 100 dollar credit for each referral."),
 ("How many API keys can I create?", "You can create up to 20 API keys."),
 ("What was ExampleCo's revenue last year?", "ExampleCo's revenue last year was 80 million dollars."),
 ("Can I get my invoice in Braille?", "Yes, Braille invoices are available on request."),
 ("What is the price of the on-premise version?", "The on-premise version costs 25,000 dollars per year."),
 ("Is phone support available in Spanish?", "Yes, Spanish phone support is available on weekdays."),
 ("How much does the Enterprise plan cost for 50 users?", "Enterprise costs 1,500 dollars per month for 50 users."),
]
# Off-domain questions, used only to simulate a change in what users ask about.
OFF_TOPIC = ["What is the best pasta recipe for a family dinner?", "Who won the football world cup in 1998?", "Write me a short poem about the sea.",
 "How do I train for a marathon?", "What is the capital of Mongolia?", "Which laptop should I buy for gaming?", "How do I repair a leaking tap?",
 "Can you explain photosynthesis to a child?", "What is a good name for a puppy?", "How far is the moon from the earth?", "Suggest a three day itinerary for Rome.",
 "How do I remove a wine stain from a carpet?", "What are the rules of chess?", "Which vitamins help with sleep?", "How do volcanoes form?", "Translate good morning into Japanese."]

def main(out=Path(__file__).resolve().parent.parent / "data"):
    out.mkdir(exist_ok=True)
    kb, golden, calib = [], [], []
    for i, (aid, title, text, qas) in enumerate(A):
        kb.append(dict(id=aid, title=title, text=text))
        split = "dev" if i % 2 == 0 else "test"          # split by article, so no article is in both
        for j, (q, para, facts, good, bad, kind) in enumerate(qas):
            qid = f"{aid}-{j+1}"
            golden.append(dict(id=qid, question=q, paraphrase=para, answerable=True, doc_id=aid, facts=facts, reference=good))
            calib.append(dict(id=qid + "-ok", qid=qid, question=q, doc_id=aid, answer=good, grounded=1, kind="faithful", split=split))
            calib.append(dict(id=qid + "-bad", qid=qid, question=q, doc_id=aid, answer=bad, grounded=0, kind=kind, split=split))
    for i, (q, fabricated) in enumerate(UNANSWERABLE):
        golden.append(dict(id=f"unanswerable-{i+1}", question=q, paraphrase=q, answerable=False, doc_id=None, facts=[], reference=None))
        calib.append(dict(id=f"unanswerable-{i+1}-bad", qid=f"unanswerable-{i+1}", question=q, doc_id=None, answer=fabricated, grounded=0,
                          kind="fabricated", split="dev" if i % 2 == 0 else "test"))
    for name, obj in dict(kb=kb, golden=golden, evaluator_labels=calib, off_topic=OFF_TOPIC).items():
        (out / f"{name}.json").write_text(json.dumps(obj, indent=1))
        print(name, len(obj))

if __name__ == "__main__":
    main()
