Imports System.Net.Http

Module Program
    Function Main(args As String()) As Integer
        Dim connection = Environment.GetEnvironmentVariable("TRIAGE_SQL")
        Dim api = If(Environment.GetEnvironmentVariable("TRIAGE_API"), "http://127.0.0.1:8000/")
        If String.IsNullOrWhiteSpace(connection) Then
            Console.Error.WriteLine("Set TRIAGE_SQL to a SQL Server connection string.")
            Return 2
        End If

        Using http As New HttpClient With {.BaseAddress = New Uri(api.TrimEnd("/"c) & "/"), .Timeout = TimeSpan.FromMinutes(5)}
            Dim saved = Triage.RunAsync(New SqlTicketStore(connection), New Classifier(http)).GetAwaiter().GetResult()
            Console.WriteLine($"{saved} tickets classified")
        End Using
        Return 0
    End Function
End Module
