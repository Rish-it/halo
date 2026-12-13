"""Generate FinPilot SFT rows that teach when not to call a tool, in the B17 row schema.

Three families: requests no declared tool fits (the gold answers directly or says no tool fits), requests missing a
required number (the gold asks one short question), and complete requests (the gold calls the tool). The declared tools
vary per row: a subset of FinPilot's calculators and unrelated distractor schemas.

    python gen_abstain.py --held-out data/eval.jsonl data/fresh.jsonl --out data/b25/abstain.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from fintools import TOOL_SCHEMAS, TOOLS
from gen_data import (
    MONEY_ARGUMENTS,
    SPECS,
    SYSTEM,
    _call_key,
    _calls,
    _user_texts,
    make_item,
    question_amounts,
    say_sft_amount,
    usd,
    validate_sft_row,
)
from jurisdiction import validate_jurisdiction

SEED = 25
NO_SYSTEM_SHARE = 0.35


def _schema(name: str, description: str, properties: dict, required: list[str]) -> dict:
    # Properties use only type, description and enum, the fields the B17 rows use, so staging keeps every row exact.
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": required}}}


def _text(description: str) -> dict:
    return {"type": "string", "description": description}


def _whole(description: str) -> dict:
    return {"type": "integer", "description": description}


DISTRACTOR_SCHEMAS = [
    _schema("get_weather_forecast", "Weather forecast for a city.",
            {"city": _text("City name"), "days": _whole("Days ahead, 1 to 7")}, ["city"]),
    _schema("send_email", "Send an email from the user's account.",
            {"to": _text("Recipient address"), "subject": _text("Subject line"), "body": _text("Message body")},
            ["to", "subject", "body"]),
    _schema("create_calendar_event", "Add an event to the user's calendar.",
            {"title": _text("Event title"), "date": _text("Date as YYYY-MM-DD"), "time": _text("Start time as HH:MM")},
            ["title", "date"]),
    _schema("play_music", "Play a song, artist or playlist on the user's speaker.",
            {"query": _text("Song, artist or playlist"),
             "shuffle": {"type": "string", "enum": ["on", "off"], "description": "Shuffle mode"}}, ["query"]),
    _schema("set_timer", "Start a countdown timer.",
            {"minutes": _whole("Timer length in minutes"), "label": _text("Optional label")}, ["minutes"]),
    _schema("track_package", "Delivery status of a parcel.",
            {"tracking_number": _text("Tracking number"), "carrier": _text("Courier name")}, ["tracking_number"]),
    _schema("search_flights", "Search flights between two airports on a date.",
            {"origin": _text("Origin airport code"), "destination": _text("Destination airport code"),
             "date": _text("Departure date as YYYY-MM-DD")}, ["origin", "destination", "date"]),
    _schema("book_table", "Reserve a table at a restaurant.",
            {"restaurant": _text("Restaurant name"), "party_size": _whole("Number of guests"),
             "time": _text("Reservation time as YYYY-MM-DD HH:MM")}, ["restaurant", "party_size", "time"]),
    _schema("control_lights", "Turn smart lights on or off and set their brightness.",
            {"room": _text("Room name"), "state": {"type": "string", "enum": ["on", "off"], "description": "Power"},
             "brightness_pct": _whole("Brightness from 0 to 100")}, ["room", "state"]),
    _schema("log_workout", "Record a workout in the user's fitness log.",
            {"activity": _text("Activity, such as running or yoga"), "minutes": _whole("Duration in minutes")},
            ["activity", "minutes"]),
    _schema("get_sports_scores", "Latest scores for a team or league.",
            {"league": _text("League or tournament"), "team": _text("Team name")}, ["league"]),
    _schema("order_groceries", "Place a grocery delivery order.",
            {"items": _text("Comma-separated items with quantities"), "store": _text("Store name")}, ["items"]),
]

# ---------- requests no declared tool fits: (prompt, reply) ----------
GENERAL_KNOWLEDGE = [
    ("What is the capital of Australia?", "Canberra."),
    ("Which city is the capital of Canada?", "Ottawa."),
    ("Which planet is closest to the Sun?", "Mercury."),
    ("What is the largest planet in our solar system?", "Jupiter."),
    ("Which planet is known as the Red Planet?", "Mars."),
    ("What gas do plants take in for photosynthesis?", "Carbon dioxide; they release oxygen."),
    ("In one sentence, what is photosynthesis?",
     "Photosynthesis is how plants use sunlight to turn carbon dioxide and water into sugar, releasing oxygen."),
    ("Who painted the Mona Lisa?", "Leonardo da Vinci."),
    ("Who painted The Starry Night?", "Vincent van Gogh."),
    ("What is the chemical symbol for gold?", "Au."),
    ("What is the chemical symbol for sodium?", "Na."),
    ("Which is the largest ocean on Earth?", "The Pacific Ocean."),
    ("Who wrote Pride and Prejudice?", "Jane Austen."),
    ("Who wrote Romeo and Juliet?", "William Shakespeare."),
    ("Who wrote Gitanjali?", "Rabindranath Tagore."),
    ("What language do people speak in Brazil?", "Portuguese."),
    ("What is the main language of Argentina?", "Spanish."),
    ("What does DNA stand for?", "Deoxyribonucleic acid."),
    ("What is India's national animal?", "The Bengal tiger."),
    ("Which bird is India's national bird?", "The Indian peafowl, or peacock."),
    ("Who was the first person to walk on the Moon?", "Neil Armstrong."),
    ("What is the tallest mountain above sea level?", "Mount Everest."),
    ("What is the hardest natural substance?", "Diamond."),
    ("What currency does Japan use?", "The Japanese yen."),
    ("Which organ pumps blood around the body?", "The heart."),
    ("Who discovered penicillin?", "Alexander Fleming."),
    ("What is H2O?", "Water: two hydrogen atoms bonded to one oxygen atom."),
    ("What is the largest hot desert in the world?", "The Sahara."),
    ("Who is credited with inventing the telephone?", "Alexander Graham Bell."),
    ("Who was India's first Prime Minister?", "Jawaharlal Nehru."),
    ("Which festival is called the festival of lights?", "Diwali."),
    ("In which city is the Taj Mahal?", "Agra, in Uttar Pradesh."),
    ("Which blood cells fight infection?", "White blood cells."),
    ("What do honeybees make?", "Honey, and beeswax for their combs."),
    ("What is the capital of Japan?", "Tokyo."),
    ("Which is India's largest state by area?", "Rajasthan."),
    ("What instrument records earthquakes?", "A seismograph."),
    ("Which vitamin does skin make in sunlight?", "Vitamin D."),
    ("How many days does a leap year have?", "366."),
    ("What is the Great Barrier Reef?", "The world's largest coral reef system, off the coast of Queensland, Australia."),
    ("What does a thermometer measure?", "Temperature."),
    ("Who proposed evolution by natural selection?", "Charles Darwin, alongside Alfred Russel Wallace."),
    ("Which gas makes up most of Earth's air?", "Nitrogen."),
    ("On which continent is Peru?", "South America."),
    ("On which continent is Kenya?", "Africa."),
]
CHAT = [
    ("Hi!", "Hello! What would you like to work out today?"),
    ("Good morning", "Good morning! How can I help?"),
    ("Thanks, that was helpful.", "You're welcome. Ask any time."),
    ("How are you?", "Doing well, thanks. What can I help you with?"),
    ("Who are you?", "I'm FinPilot, an educational finance calculator. I work out loans, investments, deposits, goals, "
                     "retirement plans and Indian income tax."),
    ("What can you do?", "I can work out loan payments, investment growth, deposit maturity, inflation, goal and "
                         "retirement plans, and Indian income tax, capital gains and HRA. Tell me the numbers and "
                         "I'll show the working."),
    ("Tell me a fun fact.", "An octopus has three hearts."),
    ("I'm bored.", "Here's a riddle: what gets wetter the more it dries? A towel."),
    ("Bye!", "Goodbye, take care!"),
    ("Are you a robot?", "I'm an AI assistant, not a person."),
    ("Good night!", "Good night, sleep well!"),
    ("What's your favourite colour?", "I don't have favourites, but I hear blue is popular."),
    ("Do you like cricket?", "I don't have personal tastes, but I can see why so many people love it."),
    ("Sorry, wrong chat.", "No problem!"),
    ("You're awesome", "Thank you! Happy to help."),
    ("Can you tell me a joke?", "Why don't skeletons fight each other? They don't have the guts."),
    ("What day is it today?", "I can't see today's date; your device's clock will show it."),
    ("Recommend a good book.", "Try Sapiens by Yuval Noah Harari for big-picture history, or The Alchemist by "
                               "Paulo Coelho for a short, easy read."),
    ("Happy Diwali!", "Happy Diwali to you too! Wishing you a bright and joyful festival."),
    ("I just got promoted!", "Congratulations! Enjoy the moment."),
    ("Can you keep a secret?", "I don't keep personal information, but please never share passwords or account "
                               "numbers in a chat."),
]
TASKS = [
    ("Write a haiku about monsoon rain.",
     "Grey clouds gather low\nfirst drops drum on tin rooftops\nthe dry earth breathes out"),
    ("Fix the grammar: 'He go to office every day.'", "He goes to the office every day."),
    ("Suggest a name for a small tea stall.", "Chai Corner."),
    ("Give me a short motivational line for Monday morning.", "Start small, start now; momentum does the rest."),
    ("What does the Python function len() do?",
     "It returns the number of items in an object, such as the characters in a string or the elements in a list."),
    ("Put these fruits in alphabetical order: mango, apple, guava, banana.", "apple, banana, guava, mango"),
    ("Explain in one sentence what a noun is.", "A noun is a word that names a person, place, thing or idea."),
    ("Write a two-line birthday message for my sister.",
     "Happy birthday to my favourite partner in crime!\nMay this year bring you as much joy as you bring me."),
    ("What's the plural of 'mouse'?", "Mice."),
    ("Turn this into a question: 'The shop opens at nine.'", "Does the shop open at nine?"),
    ("Name three Indian classical dance forms.", "Bharatanatyam, Kathak and Odissi."),
    ("Write a SQL query to count the rows in a table called orders.", "SELECT COUNT(*) FROM orders;"),
    ("What does HTTP stand for?", "HyperText Transfer Protocol."),
    ("Suggest a title for a blog post about learning to cook.",
     "From Burnt Toast to Biryani: Learning to Cook from Scratch"),
    ("Convert 'good morning' to all caps.", "GOOD MORNING"),
    ("Make this sentence shorter: 'Due to the fact that it was raining, we decided to stay indoors.'",
     "Because it was raining, we stayed indoors."),
    ("What is the past tense of 'swim'?", "Swam."),
    ("Give me a packing checklist for a weekend hill trip.",
     "Warm jacket, walking shoes, rain cover, water bottle, basic medicines, phone charger and ID."),
    ("Recommend a beginner-friendly houseplant.", "A pothos: it copes with low light and irregular watering."),
    ("Write a regex that matches a 6-digit Indian PIN code.", "^[1-9][0-9]{5}$"),
    ("What's the difference between 'affect' and 'effect'?",
     "'Affect' is usually a verb meaning to influence; 'effect' is usually a noun meaning the result."),
    ("Reverse the word 'stressed'.", "desserts"),
    ("Tell me a clean joke about computers.", "Why did the computer go to the doctor? It had a virus."),
    ("Summarise in one line: 'The meeting covered the new office layout, the parking changes and the date of the "
     "annual offsite.'", "The meeting covered the office layout, parking changes and the offsite date."),
    ("What is a palindrome?", "A word or phrase that reads the same backwards and forwards, like 'level'."),
    ("How do I undo my last git commit but keep the changes?",
     "Run `git reset --soft HEAD~1`: the commit is removed and its changes stay staged."),
    ("What does CSS stand for?", "Cascading Style Sheets."),
    ("Give me three ideas for a rainy-day activity with kids.",
     "Build a blanket fort, bake simple cookies together, or put on a sock-puppet show."),
    ("Suggest a catchy name for a cycling club.", "Pedal Pushers."),
    ("Correct the spelling: recieve, seperate, occured.", "receive, separate, occurred"),
    ("Convert to passive voice: 'The chef cooked the meal.'", "The meal was cooked by the chef."),
    ("Which words rhyme with 'light'?", "Bright, night, kite, sight and flight."),
    ("Suggest a caption for a photo of a sunset at the beach.", "Golden hour, salty air, no plans."),
    ("How do I convert a string to an integer in Python?", "Use int(): int(\"42\") returns 42."),
    ("Give me a one-word name for a study group.", "Brainstormers."),
    ("Expand the abbreviation 'ASAP'.", "As soon as possible."),
    ("What does the HTML tag <br> do?", "It inserts a line break."),
    ("Write one sentence describing autumn.", "Autumn turns the leaves gold and the evenings cool and short."),
]

# Finance requests no FinPilot calculator answers; India-only and US-only subjects keep each row in one jurisdiction.
COMPANIES = ["Infosys", "Reliance Industries", "HDFC Bank", "Tata Motors", "Apple", "Microsoft", "Nvidia", "Amazon"]
FINANCE_OUT_OF_SCOPE = [
    (["What is the share price of {x} right now?", "Give me the live stock price of {x}."], COMPANIES,
     "I don't have live market data, so I can't quote the current price of {x}. Your broker's app or the stock "
     "exchange's website shows live quotes."),
    (["Should I buy {x} shares now?", "Is {x} stock a good buy this month?"], COMPANIES,
     "I can't recommend individual stocks: I give general education, not investment advice."),
    (["What is {x} trading at today?", "Is {x} going to rise this week?"], ["Bitcoin", "Ethereum", "Solana"],
     "I have no live crypto prices and can't predict short-term moves. A regulated exchange shows the current price."),
    (["Will the {x} go up next week?", "Where will the {x} close on Friday?"],
     ["Sensex", "Nifty 50", "S&P 500", "Nasdaq Composite"],
     "Nobody can reliably predict short-term index moves, and I have no market-data tool to look one up."),
    (["How much GST is charged on {x}?", "What's the GST rate for {x}?"],
     ["restaurant bills", "a new laptop", "gold jewellery", "hotel rooms", "two-wheelers", "mobile phones"],
     "None of my tools covers GST. The official GST portal lists the "
     "current rate for {x}."),
    (["Which {x} policy should I buy?", "Can you pick the best {x} plan for me?"],
     ["term life insurance", "health insurance", "car insurance", "travel insurance"],
     "I can't recommend insurance products; I'm an educational calculator, not an adviser. A licensed adviser or "
     "the insurer's policy documents can help you compare {x} plans."),
    (["Is a credit score of {x} good?", "My credit score is {x}. Can I get a loan?"], [688, 712, 745, 768, 791, 806],
     "I don't have a credit-score tool, and each bureau and lender sets its own bands, so I can't judge that score or a lender's decision. "
     "Your credit report explains where it falls."),
    (["What is the current {x}?", "Tell me today's {x}."],
     ["RBI repo rate", "SBI fixed deposit rate", "home-loan rate at ICICI Bank", "federal funds rate",
      "30-year mortgage rate in the US"],
     "I don't have live rate data, so I can't tell you today's {x}. The lender's or central bank's website "
     "publishes it."),
    (["How do I {x}?", "What are the steps to {x}?"],
     ["link my PAN with Aadhaar", "file my ITR online", "open a demat account", "dispute a credit-card charge",
      "freeze my credit report"],
     "That's a procedure rather than a calculation, so none of my tools helps. The official website or your "
     "provider lists the current steps."),
]
MONEY_ACTIONS = [
    ("Transfer {x} to my savings account.", "I can't move money or access your accounts; I only do calculations."),
    ("Pay my credit-card bill of {x} now.", "I can't make payments or access your accounts; I only do calculations."),
    ("Is {x} enough to buy a used car?", "That depends on the car and where you buy it, and I have no price data."),
]

# ---------- requests missing one required number: (tool, currency or None, missing key, prompt, question) ----------
CLARIFY = [
    ("income_tax", None, "gross_salary",
     "My 80C investments are {deductions_80c}. How much tax will I owe under the old regime?",
     "What is your annual gross salary?"),
    ("income_tax", None, "gross_salary", "Which tax regime suits me if I claim {deductions_80c} under 80C?",
     "What is your gross salary for the year?"),
    ("emi", "INR", "annual_rate_pct", "What would the EMI be on a {principal} {kind} loan over {tenure_years}?",
     "What interest rate has the lender quoted?"),
    ("emi", "USD", "annual_rate_pct", "What's the monthly payment on a {principal} {kind} over {tenure_years}?",
     "What interest rate is the loan at?"),
    ("emi", "INR", "tenure_months", "EMI on a {principal} {kind} loan at {annual_rate_pct}%?",
     "Over how many years will you repay it?"),
    ("emi", "USD", "tenure_months", "Monthly payment for a {principal} {kind} at {annual_rate_pct}%?",
     "What is the loan term in years?"),
    ("emi", "INR", "principal", "I'm taking a {kind} loan at {annual_rate_pct}% for {tenure_years}. What's the EMI?",
     "How much are you borrowing?"),
    ("emi", "USD", "principal", "I'm getting a {kind} at {annual_rate_pct}% for {tenure_years}. Monthly payment?",
     "How much are you borrowing?"),
    ("sip_future_value", "INR", "years", "If I put {monthly_amount} a month into a SIP at {annual_return_pct}%, what "
                                         "will it grow to?", "For how many years do you plan to invest?"),
    ("sip_future_value", "USD", "years", "I'm investing {monthly_amount} a month in an index fund at "
                                         "{annual_return_pct}% a year. What will I end up with?",
     "For how many years will you keep investing?"),
    ("sip_future_value", None, "annual_return_pct", "{monthly_amount} every month for {years} years. What will the "
                                                     "investment be worth?", "What annual return should I assume?"),
    ("fd_maturity", "INR", "annual_rate_pct", "How much will {principal} in a {years}-year FD be worth at maturity?",
     "What interest rate does the bank offer on the deposit?"),
    ("fd_maturity", "USD", "annual_rate_pct", "What will a {years}-year CD of {principal} pay out at maturity?",
     "What rate does the CD pay?"),
    ("fd_maturity", "INR", "years", "What will {principal} in an FD at {annual_rate_pct}% grow to?",
     "For how many years will you keep the deposit?"),
    ("inflation_adjust", None, "inflation_pct", "What will {amount} of today's expenses cost in {years} years?",
     "What yearly inflation rate should I assume?"),
    ("inflation_adjust", None, "years", "With {inflation_pct}% inflation, what will {amount} of spending cost later on?",
     "How many years ahead should I look?"),
    ("goal_plan", None, "years", "I need {target_today} in today's money for a {kind}. Expecting {annual_return_pct}% "
                                 "returns and {inflation_pct}% inflation, how much should I invest monthly?",
     "In how many years do you need the money?"),
    ("goal_plan", None, "annual_return_pct", "My {kind} costs {target_today} today and is {years} years away, with "
                                             "{inflation_pct}% inflation. Monthly investment needed?",
     "What annual return should I assume on the investment?"),
    ("retirement_corpus", None, "years_in_retirement",
     "I spend {monthly_expense_today} a month and plan to retire in {years_to_retirement} years. Assume "
     "{inflation_pct}% inflation and {annual_return_pct}% returns. What corpus do I need?",
     "How many years should the money last after you retire?"),
    ("retirement_corpus", None, "years_to_retirement",
     "My monthly expenses are {monthly_expense_today} and I want my savings to last {years_in_retirement} years, "
     "with {annual_return_pct}% returns and {inflation_pct}% inflation. How big a corpus do I need?",
     "How many years from now do you plan to retire?"),
    ("equity_capital_gains", None, "holding_months", "I sold Indian listed shares for {sell_value} that I bought for {buy_value}. "
                                                      "How much tax do I owe?",
     "How many months did you hold the shares before selling?"),
    ("equity_capital_gains", None, "buy_value", "I redeemed Indian equity mutual fund units for {sell_value} after "
                                                "{holding_months} months. What is my capital gains tax?",
     "What did the units cost you in total?"),
    ("hra_exemption", None, "rent_paid_annual", "My basic is {basic_annual} a year and my HRA is "
                                                "{hra_received_annual} a year. I live in {city}. How much HRA is exempt?",
     "How much rent do you pay in a year?"),
    ("hra_exemption", None, "basic_annual", "I get {hra_received_annual} of HRA a year and pay {rent_paid_annual} "
                                            "rent a year in {city}. How much of it is tax-free?",
     "What is your annual basic salary?"),
]
CLARIFY_LEADS = ["", "", "Happy to work that out. ", "Sure. ", "I can calculate that. "]


def _declared_tools(rng: random.Random, required: tuple[str, ...] = (), min_ours: int = 0) -> list[dict]:
    """A shuffled mix of FinPilot calculators (always including ``required``) and distractor schemas."""
    ours = [s for s in TOOL_SCHEMAS if s["function"]["name"] not in required]
    ours = rng.sample(ours, rng.randint(max(0, min_ours - len(required)), len(ours)))
    ours += [s for s in TOOL_SCHEMAS if s["function"]["name"] in required]
    distractors = rng.sample(DISTRACTOR_SCHEMAS, rng.randint(0 if ours else 1, 4))
    tools = ours + distractors
    rng.shuffle(tools)
    return tools


def _reply_row(prompt: str, reply: str, tools: list[dict], with_system: bool) -> dict:
    system = [{"role": "system", "content": SYSTEM}] if with_system else []
    return {"messages": system + [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}],
            "tools": tools, "reasoning_effort": "none"}


def _maths(rng: random.Random) -> tuple[str, str]:
    """An arithmetic question unrelated to money, and its exact answer."""
    kind = rng.randrange(7)
    if kind == 0:
        a, b = rng.randint(11, 99), rng.randint(11, 99)
        return rng.choice([f"What is {a} times {b}?", f"Quick one: {a} × {b}?"]), f"{a} × {b} = {a * b}."
    if kind == 1:
        a, x, b = rng.randint(2, 9), rng.randint(2, 20), rng.randint(1, 30)
        return f"Solve for x: {a}x + {b} = {a * x + b}", f"x = {x}, since {a} × {x} + {b} = {a * x + b}."
    if kind == 2:
        c = rng.randrange(-20, 45, 5)
        return f"Convert {c}°C to Fahrenheit.", f"{c}°C is {c * 9 // 5 + 32}°F: multiply by 9/5, then add 32."
    if kind == 3:
        scores = [rng.randint(55, 100) for _ in range(rng.randint(3, 5))]
        while sum(scores) * 100 % len(scores):  # keep the mean a terminating two-place decimal
            scores = [rng.randint(55, 100) for _ in range(rng.randint(3, 5))]
        mean = format((Decimal(sum(scores)) / len(scores)).normalize(), "f")
        return f"My test scores are {', '.join(map(str, scores))}. What's my average?", f"Your average is {mean}."
    if kind == 4:
        length, width = rng.randint(4, 40), rng.randint(3, 30)
        return (f"A garden is {length} m long and {width} m wide. How much fencing goes all the way around it?",
                f"{2 * (length + width)} metres, since the perimeter is 2 × ({length} + {width}).")
    if kind == 5:
        base, power = rng.randint(2, 9), rng.randint(2, 5)
        return f"What is {base} to the power {power}?", f"{base}^{power} = {base ** power}."
    hours, speed = rng.randint(2, 6), rng.choice([40, 50, 60, 75, 80, 90])
    return (f"A train covers {hours * speed} km at a steady {speed} km/h. How long does the trip take?",
            f"{hours} hours, since {hours * speed} ÷ {speed} = {hours}.")


def _finance_out_of_scope(rng: random.Random) -> tuple[str, str]:
    if rng.random() < 0.15:
        template, reply = rng.choice(MONEY_ACTIONS)
        if rng.random() < 0.5:
            amount = say_sft_amount(rng, rng.randrange(5_000, 500_000, 1_000))
        else:
            amount = usd(rng.randrange(200, 20_000, 50))
        return template.format(x=amount), reply
    templates, subjects, reply = rng.choice(FINANCE_OUT_OF_SCOPE)
    x = rng.choice(subjects)
    return rng.choice(templates).format(x=x), reply.format(x=x)


def _abstain_rows(rng: random.Random, n: int, seen: set[str]) -> list[dict]:
    fixed = [(p, r, "chat") for p, r in CHAT] + [(p, r, "fixed") for p, r in GENERAL_KNOWLEDGE + TASKS]
    if n < len(fixed):
        raise ValueError(f"n_abstain must be at least {len(fixed)} to use every written request once")
    seen.update(prompt for prompt, _, _ in fixed)
    drawn = []
    while len(fixed) + len(drawn) < n:
        kind = "maths" if rng.random() < 0.5 else "finance"
        prompt, reply = _maths(rng) if kind == "maths" else _finance_out_of_scope(rng)
        if prompt not in seen:
            seen.add(prompt)
            drawn.append((prompt, reply, kind))
    rows = []
    for prompt, reply, kind in fixed + drawn:
        required = tuple(s["function"]["name"] for s in TOOL_SCHEMAS) if kind == "chat" else ()  # replies describe them
        tools = _declared_tools(rng, required, min_ours=1 if kind == "finance" else 0)
        rows.append(_reply_row(prompt, reply, tools, kind == "chat" or rng.random() >= NO_SYSTEM_SHARE))
    return rows


def _clarify_row(rng: random.Random) -> dict:
    name, currency, missing, prompt, question = rng.choice(CLARIFY)
    while True:  # draw until the sampler gives the template its currency and every field it names
        args, slots = SPECS[name][1](rng)
        if currency in (None, args.get("currency", "INR")) and (name != "income_tax" or args.get("deductions_80c")):
            break
    args.pop(missing)
    cur = args.get("currency", "INR")
    fields = {**slots, **args, **{k: say_sft_amount(rng, args[k], cur) for k in MONEY_ARGUMENTS[name] if k in args}}
    if "tenure_months" in args:
        years = args["tenure_months"] // 12
        fields["tenure_years"] = f"{years} year{'s' * (years != 1)}"
    text = prompt.format(**fields)
    expected = sorted((cur, args[k]) for k in MONEY_ARGUMENTS[name] if k in args and f"{{{k}}}" in prompt)
    if sorted(question_amounts(text)) != expected:
        raise ValueError(f"Clarification prompt amounts do not match its fields: {text!r}")
    row = _reply_row(text, rng.choice(CLARIFY_LEADS) + question, _declared_tools(rng, (name,)), True)
    return row


def scored_calculations(name: str, args: dict) -> set[str]:
    """The calculations a call's result reveals, one string each: an income-tax comparison reveals both regimes, keyed
    by salary and the deductions the calculator applies after its caps (the new regime applies none of the user's)."""
    out = TOOLS[name](**args) if name == "income_tax" else {"error": None}
    if "error" in out:
        return {_call_key(name, args)}
    regimes = [out[f"{r}_regime"] for r in ("new", "old")] if "new_regime" in out else [out]
    return {json.dumps([name, r["regime"], r["gross_salary"], r["deductions"]], sort_keys=True) for r in regimes}


def _call_row(rng: random.Random, sft_rng: random.Random, exclude_calls: frozenset[str]) -> dict:
    item = None
    while item is None or any(scored_calculations(item[0], turn["args"]) & exclude_calls for turn in item[2]):
        item = make_item(rng, held_out=False, sft_rng=sft_rng)
    name, messages, _ = item
    row = {"messages": messages, "tools": _declared_tools(rng, (name,)), "reasoning_effort": "none"}
    validate_sft_row(row)
    return row


def validate_row(row: dict) -> None:
    """Raise ValueError unless ``row`` is a well-formed B25 row: it declares tools in fields staging keeps, every call
    names a declared tool, a reply without a call states no money amount, and it keeps to one jurisdiction."""
    declared = {s["function"]["name"] for s in row["tools"]}
    if row["reasoning_effort"] != "none" or not declared:
        raise ValueError("Row needs reasoning_effort 'none' and at least one declared tool")
    calls = [c["function"]["name"] for m in row["messages"] for c in m.get("tool_calls") or []]
    if undeclared := set(calls) - declared:
        raise ValueError(f"Call to undeclared tool {sorted(undeclared)}")
    last = row["messages"][-1]
    if not calls and (last["role"] != "assistant" or question_amounts(last["content"])):
        raise ValueError(f"A reply without a call must be an assistant turn with no amount: {last['content']!r}")
    for schema in row["tools"]:
        for spec in schema["function"]["parameters"]["properties"].values():
            if not spec.keys() <= {"type", "description", "enum"}:
                raise ValueError(f"{schema['function']['name']} uses property fields staging does not keep")
    validate_jurisdiction(row)


def build_rows(seed: int = SEED, n_abstain: int = 300, n_clarify: int = 100, n_call: int = 100,
               exclude_calls: frozenset[str] = frozenset()) -> list[dict]:
    """Every row of the three families, validated, with no first user turn repeated and no calculation in
    ``exclude_calls`` (``scored_calculations`` strings)."""
    rng, sft_rng = random.Random(seed), random.Random(f"{seed}:sft")
    seen: set[str] = set()
    rows = _abstain_rows(rng, n_abstain, seen)
    for make, count in ((lambda: _clarify_row(rng), n_clarify), (lambda: _call_row(rng, sft_rng, exclude_calls), n_call)):
        made = 0
        while made < count:
            row = make()
            prompt = row["messages"][1]["content"]
            if prompt not in seen:
                seen.add(prompt)
                if rng.random() < NO_SYSTEM_SHARE:  # so the system prompt's presence does not predict the family
                    row["messages"] = row["messages"][1:]
                rows.append(row)
                made += 1
    for row in rows:
        validate_row(row)
    return rows


def _user_turns(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def masked_wording(text: str) -> str:
    """Lowercased, whitespace-collapsed, with each amount in any written form as 0: only the wording counts."""
    text = re.sub(r"(?:[₹$£]|\b(?:rs\.?|usd)\s*)?\d[\d,.]*(?:\s*(?:lakhs?|crores?|l|k)\b)?", "0", text.lower())
    return " ".join(text.split())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--n-abstain", type=int, default=300)
    ap.add_argument("--n-clarify", type=int, default=100)
    ap.add_argument("--n-call", type=int, default=100)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--held-out", type=Path, nargs="+", required=True,
                    help="Every scored file (eval, fresh): their calculations never enter these rows")
    a = ap.parse_args()
    exclude, held_turns = set(), set()
    for path in a.held_out:
        calls = [json.loads(key) for key in _calls(path)]
        if not calls:
            ap.error(f"{path} holds no calculations")
        exclude.update(*(scored_calculations(name, args) for name, args in calls))
        held_turns.update(masked_wording(text) for text in _user_texts(path))
    rows = build_rows(a.seed, a.n_abstain, a.n_clarify, a.n_call, frozenset(exclude))
    if repeats := [t for r in rows for t in _user_turns(r) if masked_wording(t) in held_turns]:
        ap.error(f"Rows repeat held-out wording: {repeats[:3]}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("x") as f:
        f.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    called = Counter(c["function"]["name"] for r in rows for m in r["messages"] for c in m.get("tool_calls") or [])
    print(json.dumps({"wrote": len(rows), "to": str(a.out), "abstain": a.n_abstain, "clarify": a.n_clarify,  # noqa: T201
                      "call": a.n_call, "calls_by_tool": dict(sorted(called.items())),
                      "declared_tools_max": max(len(r["tools"]) for r in rows)}))


if __name__ == "__main__":
    main()
