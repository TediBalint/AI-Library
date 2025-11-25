using AI_Library.Data.Series;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Channels;
using System.Threading.Tasks;

namespace TestProject
{
	public class SeriesTests
	{
		public static void BasicTests()
		{
			Series<double> a = new Series<double>([..Enumerable.Range(0, 10)]);
			Series<double> b = new Series<double>([..Enumerable.Range(0, 10)]);
			Console.WriteLine(a);
			Console.WriteLine(a.loc(3));
			Console.WriteLine(a*b);
			Console.WriteLine(a/3.0);
			Console.WriteLine(a.astype<int, int>());
		}
		
	}
}
