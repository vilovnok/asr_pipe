
import json
from pathlib import Path

from llm import GigaChatClient
from special_tags_model import GigaChatSpecialTagsModel
from prompt.special_tags_markup import system_prompt as system_prompt_markup
from prompt.extract_foreign_content_prompt import system_prompt as system_prompt_foreign

# --------------------------------------------------
# Тестовые тексты
# --------------------------------------------------

TEST_TEXTS = [
    """
    The criteria to have to be able to use this insect direct product and also insect as a high value products in terms of palaci depication. So it's practically emerging a new field, and this is what we are doing research on. So first we have to look at the halal. You know the process in the production includes the uh criteria for safety, cleanliness, ethical sourcing. And also absence in the of harm in the insect direct products, so we want to make sure that they are safe basically and also uh we have to assess the insect product. We have to evaluate the species uh if we are using uh crickets or graphs for us, for example, what uh they are wearing conditions processing and contamination risk which is key to hular compliance. Currently we can see these products in the market in Malaysia it's not yet labeled as halal so we want to make sure that all of these safety aspects are being considered collaboration for assurance halal assurance requires a scholars, scientists and certification bodies to work together effectively, which is what our institute also focused on and also we don't want to all because all of these criteria and assessment you know and that we have to conduct but we still want to be innovative we want to do research that supports innovation by ensuring the integrity in consumer trust from early development stages next slide please. Right, so this is an example where in my research we have discovered that in the Singles Behane there's a unique and rare sugar called uh trihadudos. It's a disacchite, but unlike uh other disacrates, these sugars have a benefits like lower glycemic response, and this research has been published in many scientific journals you can look it up. And also we discovered there's also very unique microbiome in distinguished uh the honey microorganism in the stingles be honey which ribe the fermentation and uh also could produce bioactive compounds and we want to look at safety and product stability as well. So in terms of parallel assurance and quality control we study all these so that we can enhance uh the product that are produced from the stimulus beproduct next please. In the terms of the microbiome fermentation and highlight assurance, microbio communities can drive fermentation and enzymatic process that artificial in the insect derive product development there has to be one fermentation standards from the fold by. Ögytet that we have made modern a critical tools such as microbio profiling, metabolomic analysis, so that we can enable science driven halal assurance and also evidence based decision. More than that, we have to incorporate the Halal Governance aspect where. scientific data and the transparency should be strengthened next. Nice áddi case studies of byproducts from insects first we can look at antimicrobial peptides and for example natural insect defense molecules such as sipho fees defense ins and glosocyms and these compounds, these molecules can act as antimicrobes. And because of the issues of the current antibiotic resistance, this can be used as a potential alternative to antibiotics currently are not commercialized yet they're still under development for medical use. For another case study, you can see for enzymatic protein hydrolysis and this compound has been commercialized. It has been found to improve nutrium absorption and applied in animal feed and pet food as you can see in the photo this company is the first company to obtain authorization to commercialize the midwork proteins for dog food in the United States now the research is expanding towards human nutrition and the global insect protein hydroxide markets is currently uh is uh three hundred ninety five million uh USD and expected to reach USD two billion by twenty thirty four next slide. So what are the um in terms of bioecanomic value can look at uh product diversification and also sustainability advantages of insects byproducts? Next slide. Right, so um, how does this byproduct can uh affect function in the close look by your economy? So insights can convert organic waste into valuable proteins, oils, minimize environment impacts in a close loop system. Inside farmings also can be integrated with agriculture and food processing to reduce waste and produce functional compounds. So basically they can increase the value of food and waste food lead to a higher compound with higher value insights by border also can support economic resilience and environmental sustainability by feeding food and industrial value chain other than that insects by system promote ethical sustainability combined environmental ship with halal values and rural development as well next. Other than that, we can see that uh there are diverse applications not just for food purposes, not just functional food or uh nutriceuticals. They can also be applied such uh such as in cosmetic and industrial sectors. You can see here the list can be such as insect protein or the lipids application, chitine, and catosine and anti microbioptides. Het kjentims of economic and sustainability advantages, deshalb farmings offer scalable operations with smaller farms or industrial levels and in Southeast Asia they also a very big large farms in Island currently and other countries are also looking for expanded these industry lower resource requirement also lead to reduced production costs and smaller environmental footprint hala certification can expand the access to rapidly growing global halal markets, enhance economic opportunities once we have set the what are the guidelines for increased by product and accident that the strong sustainability credentials can attract environmentally conscious consumers and strengthen the market positioning next slide we have no more time please want to know it please okay can you do the last slide then that's the last slide. Laste oli to say that the future of insect biotechnology depends on integrating scientific innovations with high integrity and transform a sustainable resource into a globally trusted bioeconomy in terms of future research and developments. It's worth to look at the microbiome science, the enzyme and biocatalyst development bioactive compound that can be produced from insects by products and future product development pathways and post last but not least to integrate the halal aspects into all of these future research. Thank you, thank you very much. Thank you very much. Your report was brilliant and useful for us thank Dr. Mider. Уважаемые коллеги, мы переходим к следующему нашему докладу, не менее важному, мы с вами живем в цифровую эпоху, и поэтому те инструменты, которые сегодня используются в контексте производства халяль-органической продукции, — тоже немаловажны. И тема: \"Цифровая маркировка блокчейн в прослеживаемости халяль-цепочки. Наука против фальсификации\", нам расскажет генеральный директора международного центра стандартизации сертифи...
    """.strip(),
]


# --------------------------------------------------
# Инициализация модели
# --------------------------------------------------

model = GigaChatSpecialTagsModel(
    client=GigaChatClient(
        provider="direct",
        temperature=0.05,
    ),
    system_prompt=system_prompt_foreign,
)


# --------------------------------------------------
# Инференс
# --------------------------------------------------

for index, text in enumerate(TEST_TEXTS, start=1):

    print("\n" + "=" * 80)
    print(f"ТЕСТ №{index}")
    print("=" * 80)

    result = model.classify(text)

    print("\nРАЗМЕЧЕННЫЙ ТЕКСТ:\n")
    print(result["text"])

    print("\nНАЙДЕННЫЕ СПЕЦИАЛЬНЫЕ ТЕГИ:\n")

    for tag, fragments in result["tagged_fragments"].items():

        print(f"<{tag}>:")

        if fragments:
            for fragment in fragments:
                print(f"  - {fragment}")
        else:
            print("  Нет")

    print("\n" + "-" * 80)
