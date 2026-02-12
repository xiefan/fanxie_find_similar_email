The project is to find similar emails from a given email the email folders.

The given smaple email coudl be new or from the folder

MVP:
we use only use a small aorund 500 ~ 1000 emails in this project

class EmailEncoder:
1, load precomputed encoder like T5
2, APIs:
def encoder (email: Email) -> str
def findSimilar (embedding: str) -> List[Email]
3, Storage:
Dict{embedding: Email}

We need a dataclasse for Email, in this one, we only care about the email content.



#extracting the email content.
There is a list of email files in the email/.
Please extract only subject and email content from the example email files. 
There could be html email content for example in email_1087, please extract plantest from
the email. 


#UnitTest for email content extractor:
Implement unit tests for golden path of the email extracting methods, testing:
1, no content
2, only one line content
3, html content, but we only extract text.

