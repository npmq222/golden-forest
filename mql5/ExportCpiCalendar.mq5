// Read only: writes the US CPI rows of the built-in economic calendar, 2007 to the end of 2019, to MQL5\Files\us_cpi_calendar.csv.
// No trading function is called. Times are trade server times. Empty numbers mean "not in the calendar".
#property script_show_inputs false

string Num(bool has, double v) { return has ? DoubleToString(v, 4) : ""; }

void OnStart()
  {
   MqlCalendarEvent ev[];
   for(int k = 0; k < 90 && CalendarEventByCountry("US", ev) <= 0; k++)
      Sleep(2000);
   int f = FileOpen("us_cpi_calendar.csv", FILE_WRITE | FILE_CSV | FILE_ANSI, ';', CP_UTF8);
   if(f == INVALID_HANDLE)
      return;
   FileWrite(f, "event_id", "event_code", "name", "unit", "value_id", "time", "period", "revision", "actual", "forecast", "previous", "revised_previous");
   for(int i = 0; i < ArraySize(ev); i++)
     {
      if(StringFind(ev[i].name, "CPI") < 0 && StringFind(ev[i].name, "Consumer Price") < 0)
         continue;
      MqlCalendarValue v[];
      for(int k = 0; k < 10 && CalendarValueHistoryByEvent(ev[i].id, v, D'2007.01.01', D'2020.01.01') <= 0; k++)
         Sleep(1000);
      for(int j = 0; j < ArraySize(v); j++)
         FileWrite(f, IntegerToString(ev[i].id), ev[i].event_code, ev[i].name, EnumToString(ev[i].unit), IntegerToString(v[j].id), TimeToString(v[j].time), TimeToString(v[j].period, TIME_DATE),
                   IntegerToString(v[j].revision), Num(v[j].HasActualValue(), v[j].GetActualValue()), Num(v[j].HasForecastValue(), v[j].GetForecastValue()),
                   Num(v[j].HasPreviousValue(), v[j].GetPreviousValue()), Num(v[j].HasRevisedValue(), v[j].GetRevisedValue()));
     }
   FileWrite(f, "end", IntegerToString(ArraySize(ev)), TimeToString(TimeTradeServer()), TimeToString(TimeGMT()), "", "", "", "", "", "", "", "");
   FileClose(f);
  }
