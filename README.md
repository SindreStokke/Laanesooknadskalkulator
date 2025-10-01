Dette er koden til et gruppeprosjekt skrevet av meg (Sindre Stokke) i samarbeid med Bastian Undheim Øian og Harald Norvald Stabbetorp, i kurset TIN100.

## Preview
Brukergrensesnittet ser slik ut:
![Rapport-figur-ferdig-applikasjon](bilder/rapport-figur-ferdig-applikasjon.png)

## Bakgrunn
Flere banker ser på muligheter til å digitalisere og automatisere flere og flere prosesser, inkludert behandlingen av lånesøknader. Ved å få automatisert denne prosessen kan dette få bankene til å spare tid og dermed penger. Problemet med å la en algoritme bestemme om lån skal innvilges eller ikke er at den sjeldent forteller hvordan utfallet kom til. Gruppen tar dermed for seg denne problemstillingen: 
Hvordan kan man automatisere prosesseringen av godkjenning av lånesøknader og samtidig gi forbrukeren mulighet til å se hva som påvirker om en søknad blir godkjent eller ikke? 

## Krav og spesifikasjoner
For å kunne reprodusere våre resultater er det nødvendig å bruke samme versjon av de ulike pakkene og programvaren. Operativsystemet som blir brukt er Windows 10 versjon 10.0.19045 og python skriptet ble laget i spyder versjon 3.10. I selve kodene er det også brukt en god del forskjellige pakker med ulike versjoner som er samlet i tabellen under.
| Pakker               | Versjon |
|----------------------|--------|
| Pandas               | 1.5.3  |
| Scikit-learn (Sklearn)| 1.2.2 |
| SHAP                 | 0.44.0 |
| Streamlit            | 1.29.0 |
| Joblib               | 1.2.0  |
| Numpy                | 1.24.3 |
| Matplotlib           | 3.7.1  |
| Mlxtend              | 0.22.0 |
| Missingno            | 0.4.2  |

## Metode
Det sentrale designkonseptet bak vår løsning er å gjøre lånesøknadsprosessen enkel, tilgjengelig og rask ved å integrere maskinlæringsteknologi. Brukeren blir bedt om å legge inn nødvendig informasjon i en slags kalkulator. Den inkluderer variabler som inntekt, kjønn, sivilstatus, utdanningsnivå, og ansettelsesstatus, blant annet. Denne datainnsamlingen med så mange faktorer som mulig er viktig for å danne et helhetlig bilde av lånesøkerens økonomiske situasjon.

Når brukeren har levert inn dataene, begynner maskinlæringsmodellen. Denne modellen er trent på et datasett bestående av mange tusen tidligere lånesøknader, og dens formål er å predikere sannsynligheten for at en gitt lånesøknad blir innvilget. Ved å analysere mønstre og sammenhenger i historiske data, gir modellen en objektiv vurdering av risikoen knyttet til låneforespørselen.

Bruk av maskinlæring gir oss muligheten til å ta hensyn til komplekse variabler og deres påvirkning på lånebeslutningen. Dette resulterer i en mer presis og automatisert vurdering av lånesøknader, som ikke bare reduserer ventetiden for brukeren, men også eliminerer subjektive elementer som kan påvirke beslutningsprosessen.

Vår tilnærming er designet med sikte på å gjøre lånesøknadsprosessen transparent og forståelig for brukeren. Brukeren får innsikt i hvordan beslutningene blir tatt, og vår modell vil kunne fortelle hvilke faktorer som påvirker resultatet i høyest grad.

### Datasett
Dataen som gruppen har fått tilgjengelig til dette prosjektet er to datasett, et for trening og et for testing. Treningssettet består av 614 rader noe som kanskje er litt lite med hensyn til antall kolonner som er 12. Testsettet har 367 rader noe som hadde vært en god størrelse til treningssettet vis vi kunne ha brukt det. Problemet er at i testsettet finnes ikke kolonnen som forteller om et lån vil bli godkjent eller ikke. Ved å ikke ha denne kan ikke testsettet brukes til å se om modellen predikerer riktig eller feil. 

Som vist i korrelasjonsmatrisen, er kreditthistorie den eneste kolonnen som selvstendig er godt korrelert med hvorvidt man får lånesøknaden godkjent.
<img src="bilder/rapport-figur-korrelasjonsplot-av-dataene.png" width="600" alt="Rapport-figur-korrelasjonsplot-av-dataene">

### Systemarkitektur
Systemarkitekturen vår er designet for å integrere maskinlæringsmodellen sømløst med en brukervennlig frontend ved hjelp av Python-bibliotekene Streamlit og SHAP (SHapley Additive exPlanations).

Den viktigste komponenten i vår løsning er en Random Forest-maskinlæringsmodell. Denne modellen er trent på et omfattende datasett. For å optimalisere modellens ytelse, har vi benyttet oss av parameteroptimalisering ved hjelp av modeller som GridSearchCV for å identifisere de beste parameterne for trenings settet. Neste skrittet i å få det satt sammen er å få en enkel måte for brukeren å interagere med nettsiden. 

Frontend med Streamlit er blitt brukt for å få et enkelt grensesnitt. For å gi en intuitiv opplevelse har vi implementert nettside generering ved hjelp av Streamlit, et Python-bibliotek for rask utvikling av webapplikasjoner. Streamlit gir brukerne muligheten til å enkelt legge inn nødvendig informasjon i kalkulatoren, som inntekt og annet. Dette grensesnittet gjør det lett for brukeren å forstå hva som skjer, og hva de får returnert av maskinlæringsmodellen, og gir en enkel og effektiv måte å initiere låneevalueringen. Videre skal vi forklare hvordan beslutningen ble gjort.

For å gjøre modellens avgjørelser transparente og forståelige for brukeren må vi implementere en metode som kan vise hvor beslutningene kommer fra. Derfor integrerer vi SHAP-biblioteket i Python. Dette gir en detaljert forklaring av hvilke faktorer som har mest innflytelse på modellens prediksjoner. Brukeren får dermed et innsiktsfullt sammendrag av hvordan deres individuelle data påvirker sannsynligheten for låneinnvilgelse.

Samlet sett sikrer denne arkitekturen at både teknisk avansert maskinlæring og en brukervennlig frontend kombineres for å optimalisere lånesøknadsprosessen. Resultatene av maskinlæringsmodellen blir effektivt presentert for brukeren gjennom et tilgjengelig og forklarende grensesnitt.
![Rapport-figur-systemarkitektur](bilder/rapport-figur-systemarkitektur.png)

### Preprosessering av data
For å kunne utvikle en maskinlæringsmodell er det viktig å ha et datasett som det er mulig å jobbe med. Gruppen starter dermed å se hva slags data vi har tilgjengelig. I treningsdatasettet består av følgende kolonner:
![Rapport-figur-utforming-av-datasettet](bilder/rapport-figur-utforming-av-datasettet.png)

Følgende figur viser en fargemarkert illustrasjon av hvilke celler i datasettet som mangler verdier.
![Rapport-figur-manglende-verdier-i-datasettet](bilder/rapport-figur-manglende-verdier-i-datasettet.png)

Som mulig å se på tabellen over finnes det enkelte celler som mangler verdier. Dette er et problem siden maskinlæringsmodeller er avhengig av fulle datasett. Gruppen velger derfor å bruke funksjonen SimpleImputer som erstatter de manglende verdiene med verdiene som har flest oppføringer i hver kolonne. Dette fører til at vi har 614 ulike datainnføringer som vi kan bygge modellen vår på.

Ved å bruke de 5 første radene ser vi at vi har flere forskjellige datatyper mellom de forskjellige kolonnene. Det er 4 numeriske kolonner med kontinuerlige verdier, de er som følger: Applicantincome, Coapplicantincome, LoanAmount og Loan_Amount_Term. Kolonnene med numeriske verdier trenger lite prosessering for å bruke en maskinlæringsmodell til å lage en prediksjonsmodell. Gruppen kan skalere kolonnene, men med tanke på at det vil bli brukt en random forest modell vil ikke dette kunne føre til en bedre modell, så gruppen velger å ikke skalere dataen.  

Følgende kolonner har kategoriske variabler: Loan_ID, Gender, Married, Dependents, Education, Self_Employeed, Credit_History, Property_Area og Loan_Status. Kategoriske variabler er verdier som kun har hele verdier og som må bli endret til binære verdier for å kunne bli behandlet av en maskinlæringsmodell. Ved å ta i bruk funksjonen pd.get_dummies vil de kategoriske verdiene bli gjort om til binære verdier, men ved å gjøre dette får gruppen flere kolonner for å håndtere kategoriske kolonner med flere forskjellige verdier. Datasettet får dermed flere kolonner som gjør det mulig å få en bedre ML-modell, men siden vi skal ta inn input verdier blir det mer kode for å sørge for at verdiene blir plasser riktig. Dette er datasettet etter bruken av funksjonen pd.get_dummies:

### Random forest modellen
Gruppen valgte å aktivere en random forest classifier fra sklearn biblioteket. For å kunne finne den beste mulige modellen ble det så brukt en gridsearch og cross validation for å gå igjennom flere ulike modellsammensetninger for å få den beste modellen. F1-score ble brukt for å måle hvor godt modellen gjorde det i forhold til de ulike parameterne. Etter å ha trent den best modellen brukes funksjonen predict på test-datasettet for å se om lånesøknaden vil bli godkjent eller ikke. Valget ble også gjort å trene modellen i et eget script. Dette gjør at modellen kun trengs å trenes en gang ved oppstarten av applikasjonen. 

For å kunne få en god forklaring på hvordan modellen tok sine valg, implementerte gruppen også shap biblioteket. Dette gjorde at gruppen måtte få kalkulert shap verdier som er spesifisert for en trebasert modell. Ved å ha beregnet disse verdiene blir det mulighet til å lage et force plot som begrunner utfallet av modellen.

### Brukergrensesnitt
For brukergrensensittet brukte vi streamlit. Målet ved å bruke streamlit er å kunne få laget en enkel og brukervennlig nettside for brukeren. Her er det lagt inn ulike glidervelgere og avhukingsbokser for brukerne til å velge det som passer dem. Dette burde gjøre systemet enkelt og brukervennlig.

Etter at brukeren har lagt inn informasjonen sin vil dette bli lagt til i datasettet på riktig plass. Brukerne vil så få beskjed om de har muligheten til å kunne få lån eller ikke. Dette blir da bestemt på bakgrunn av modellen som er trent. For å få nettsiden til å være mer effektiv er modellen trent i et annet script slik at den ikke må trenes hver gang brukeren endrer på informasjonen som blir lagt inn. I tillegg vil de få beskjed om hva som påvirket avgjørelsen i positiv og negativ retning via force plottet.

![Rapport-figur-ferdig-applikasjon](bilder/rapport-figur-ferdig-applikasjon.png)


## Simulering og resultater
I simuleringen har vi testet lånesøkerkalkulatoren fra brukerens perspektiv ved å sette inn mange forskjellige kombinasjoner av verdier og se hva resultatet blir. Grunnen til dette er for å kvalitetssikre at resultater er konsekvente og modellen er nøyaktig.

Et utdrag av resultatene fra simuleringene vi kjørte vises i følgende tabell, der hver rad representerer en simulering. “Innvilget?”-kolonnen representerer hvorvidt kalkulatoren estimerer at lånet vil bli innvilget og hver kolonne representerer kategorier for input-verdier.

![Figur-resultater-etter-simulering](bilder/rapport-figur-resultater-etter-simulering.png)

Som vi ser fra tabellen virker “credit history” til å være den største faktoren i hvorvidt man får innfridd lån. Dersom man har “credit history” skal det veldig mye til å få innfridd lån, og vi oppnådde det kun i én simulering. Den simuleringen der vi oppnådde innvilgelse på tross av at brukeren har “credit history” virker til å være en meningsløs outlier ettersom det ikke gir noe mening at sjansen for få innvilget lån øker når inntekten senkes til 0. Dersom man ikke har “credit history” er man kanskje garantert å få innfridd lån, uansett hvor høyt lånebeløpet er eller hvor lav søkerens inntekt er.

“Force plot”-verdien virker til å gå opp når sannsynligheten for lån øker og ned når sannsynligheten avtar. Terskelverdien virker til å ligge mellom 0,88 og 0,86 ettersom høyeste “force plot”-verdi vi fikk ved avslag var 0,86 og laveste “force plot”-verdi vi fikk ved innvilgelse var 0,88.

En ting vi testet etter var hvorvidt modellen vår var kjønnsdiskriminerende. Vi gjennomførte 5 forsøk med forskjellige utvalg av inputverdier der vi varierte kjønnet mens vi holdt alle andre variabler konstante. Resultatet ble at modellen ga best force plot verdi for “mann” i 2 av forsøkene og best force plot verdi for “kvinne” i 3 av forsøkene. Siden modellen vår ikke konsekvent fordelsbehandler ett kjønn over et annet, er den ikke kjønnsdiskriminerende.


## Konklusjon
I denne sammenhengen så har vårt prosjekt team satt sammen en modell som så effektivt som mulig kunne score om et lån ville bli innvilget eller fått avslag. Modellen er satt sammen med metoden Random Forrest Classifier fra maskinlæring. En effektiv metode til å finne de viktigste faktorene for å gjøre et valg i klassifiseringen. Den består av en flertallsavstemning av flere beslutningstrær. Det er derfor den ansees som den sterkeste klassifiserings metoden i multidimensjonale data. Evnen til å hente ut viktige faktorer, samtidig som den velger et gjennomsnitt av flere modeller. Dette gjør metoden kraftig, men noe langsommere.

Modellen ble trent opp med gridsearch for å finne de beste parameterne mulig for dette datasettet. Datasettet på ca 650 linjer inkluderte mange faktorer som ga modellen god innsikt i hva som var viktig og ikke. Med shap får kunden se hvilke faktorer som er viktige for avgjørelsen og streamlit gir et godt grensesnitt. Modellen vår klarte med 87% treffsikkerhet å finne om søknadene ble godkjent eller avvist. Et nok så godt resultat, men om det er godt nok til å utnytte som erstatning til standard lånesøknad prosess er usikkert. Et tilfredsstillende nivå ville nok for mange vært på minimum 90%, og så bra er ikke modellen.

Basert på vårt arbeid, ser vi for oss at det er noen ting som kan gjøres om igjen. Teamet har gjort sitt beste for å finne den beste metoden å gjøre oppgaven på. Det er dog informasjon som man finner ut av underveis, som endrer på hvordan man ville ha gjort oppgaven. Et mulig problem som hindrer Random Forest modellen er dens vektlegging på de viktigste faktorene. Dette ser vi i modellen ettersom modellen fant ut at credit score var en ekstremt viktig faktor. Den ser på faktoren som såpass viktig at den hovedsakelig bruker denne faktoren til å bedømme om lånet er godkjent eller ikke. Det gir et godt estimat, så modellen har skjønt at credit history er viktig, men den mener at det er så viktig at det er vanskelig å tippe den over. Eksempel på dette kan man se i simulering seksjonen av artikkelen. En ide er å prøve andre metoder, eller varianter av random forrest.

## Videre arbeid
Det er mange ting man kunne ha gjort annerledes dersom man skulle gjort prosjektet på nytt. Man kunne prøvd en annen metode, brukt lengre tid på å tune modellen slik man ønsker og man kunne sett på om datasettet er av tilstrekkelig kvalitet. Til å begynne med, er det en ide å teste ut flere metoder. Random forrest er kjent som den sterkeste algoritmen for multidimensjonale datasett. Årsaken til at Random Forrest ble valgt ut så tidlig i prosjektet var fordi den enkelt kunne bli implementert i shap, forklarings verktøyet. Og med kunnskapen om random forrest ble det er enkelt valg. Allikevel kunne det vært smart å nøye teste andre metoder for treffsikkerhet. Dersom en modell treffer mye bedre, men uten mulighet for beskrivelse i shap, så ville det vært en mulighet å finne et annet verktøy. 

Forhåpentligvis vil man i et nytt prosjekt få mer tid. Da kan man hindre flere problemer vi støtet på. Underveis i prosjektet diskuterte vi om modellen er nøyaktig nok. Noe som vi fortsatt er usikre på. Modellen er for fokusert på noen variabler, spesielt credit history. Ekstra tuning kunne ha hjulpet med å rette opp i dette problemet. Teamet var i ferd med å teste andre metoder også, men besluttet å avslutte det, ettersom testing av andre modeller tok lang tid. 

Et åpenbart område for forbedring er datasettet som modellen ble trent på. I et problem med søknadsbehandling, med mange dimensjoner og sammenhenger blir datamengde essensielt. Med 11 ulike egenskaper til å beskrive data, er det usikkert om et datasett på 614 rader er tilstrekkelig til å fange det hele bildet.  I tillegg hadde 149 rader - 24% av radene - manglende verdier. Dette reduserer maskinlæringsmodellens treningsmateriell ytterligere. Til et nytt prosjekt er et forslag å kreve mer data, eller å nekte å lage en så komplisert metode. Med mindre mer data gis til teamet, kan ikke et slikt prosjekt gjøres på et tilstrekkelig nivå.

